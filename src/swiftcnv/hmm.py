import os
import logging
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import logsumexp
from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN
from sklearn.decomposition import PCA
from sklearn.mixture import BayesianGaussianMixture
from joblib import Parallel, delayed

from . import utils



logger = logging.getLogger('SwiftCNV')


class CNVHMM:
	'''A 3-state HMM for CNV segmentation (inferCNV i3 implementation)

	States
	------
	0 : Loss
	1 : Neutral (2 copies / diploid)
	2 : Gain

	Parameters
	----------
	n_states : int
	    Number of HMM states (default=3 for i3).
	neutral_state : int or None
	    Index of the neutral state. Defaults to 1 for 3 states and 2 for 6.
	transition_prob : float or None
	    Probability of transitioning to each *other* state at each step.
	expected_segment_length : float
	    Expected state duration, in genes, used when transition_prob is None.
	aggregation : {'mean', 'median'}
	    Cell aggregation method for group-level HMM segmentation.
	'''

	default_means = {
		3: np.array([-0.15, 0.0, 0.15]),
		6: np.array([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
	}
	default_sd = 0.08

	def __init__(self, n_states=3, neutral_state=None, transition_prob=None,
				 expected_segment_length=100, emission_means=None, emission_sds=None,
				 gene_groups=None, aggregation='mean'):
		if n_states not in [3, 6]:
			raise ValueError(f'Unsupported n_states "{n_states}", must be 3 or 6')
		self.n_states = n_states

		# CHAT: Use the correct neutral-state index for each default emission scheme.
		if neutral_state is None:
			neutral_state = {3: 1, 6: 2}[n_states]
		if neutral_state < 0 or neutral_state >= n_states:
			raise ValueError('neutral_state must be a valid state index')
		self.neutral_state = neutral_state

		# CHAT: Derive transition probabilities from an interpretable expected segment length.
		if transition_prob is None:
			if not np.isfinite(expected_segment_length) or expected_segment_length <= 0:
				raise ValueError('expected_segment_length must be a positive finite value')
			transition_prob = 1.0 / ((n_states - 1) * expected_segment_length)
		if not np.isfinite(transition_prob) or transition_prob < 0 or (n_states - 1) * transition_prob >= 1:
			raise ValueError('transition_prob must be non-negative and keep transition rows valid')
		trans = np.full((n_states, n_states), transition_prob, dtype=float)
		np.fill_diagonal(trans, 1.0 - (n_states - 1) * transition_prob)
		self.log_trans = np.log(trans)

		# Initial state probabilities heavily favor the neutral state at each arm start.
		pi = np.full(n_states, 0.01)
		pi[neutral_state] = 1.0
		pi /= pi.sum()
		self.log_pi = np.log(pi)

		# CHAT: Keep the established 3-state emissions and align the 6-state neutral index.
		if emission_means is None:
			self.emission_means = self.default_means[n_states]
		else:
			self.emission_means = np.asarray(emission_means, dtype=float)

		if emission_sds is None:
			self.emission_sds = np.full(n_states, self.default_sd)
		else:
			self.emission_sds = np.asarray(emission_sds, dtype=float)
		if self.emission_means.shape != (n_states,) or self.emission_sds.shape != (n_states,):
			raise ValueError('emission_means and emission_sds must contain one value per state')
		if (np.any(~np.isfinite(self.emission_means)) or np.any(~np.isfinite(self.emission_sds)) or
				np.any(self.emission_sds <= 0)):
			raise ValueError('Emission means must be finite and emission standard deviations positive')

		# CHAT: Support missing gene groups and validate boundaries before segmentation.
		if gene_groups is None:
			self.gene_groups = None
			self.gene_groups_bounds = None
		else:
			self.gene_groups = np.asarray(gene_groups)
			if self.gene_groups.ndim != 1 or len(self.gene_groups) == 0:
				raise ValueError('gene_groups must be a non-empty one-dimensional array')
			if pd.isna(self.gene_groups).any():
				raise ValueError('gene_groups cannot contain missing values')
			self.gene_groups_bounds = np.r_[
				0, np.flatnonzero(self.gene_groups[1:] != self.gene_groups[:-1]) + 1,
				len(self.gene_groups)
			]

		# CHAT: Allow robust median aggregation as an alternative to the original mean.
		if aggregation not in ['mean', 'median']:
			raise ValueError("aggregation must be either 'mean' or 'median'")
		self.aggregation = aggregation


	def _log_emission(self, obs):
		'''Return (T, n_states) log-emission probabilities.
		'''
		obs = np.asarray(obs, dtype=float)
		# CHAT: Vectorize emission evaluation and reject invalid observations early.
		if obs.ndim != 1:
			raise ValueError('obs must be a one-dimensional array')
		if np.any(~np.isfinite(obs)):
			raise ValueError('obs must contain only finite values')
		return norm.logpdf(
			obs[:, np.newaxis],
			loc=self.emission_means[np.newaxis, :],
			scale=self.emission_sds[np.newaxis, :]
		)


	def viterbi(self, obs):
		'''Run the Viterbi algorithm to find the most likely state sequence.

		Parameters
		----------
		obs : np.ndarray, shape (T,)
		    Observed values (e.g. smoothed log2 ratios for one cell).

		Returns
		-------
		np.ndarray, shape (T,)
		    Most likely state at each position.
		'''

		obs = np.asarray(obs, dtype=float)
		if obs.size == 0:
			return np.empty(0, dtype=int)
		log_e = self._log_emission(obs)
		T = len(obs)
		S = self.n_states

		# Viterbi tables
		V = np.full((T, S), -np.inf)
		bp = np.zeros((T, S), dtype=int)

		V[0] = self.log_pi + log_e[0]
		for t in range(1, T):
			trans_scores = V[t - 1, :, np.newaxis] + self.log_trans
			bp[t] = np.argmax(trans_scores, axis=0)
			V[t] = trans_scores[bp[t], np.arange(S)] + log_e[t]

		# Back-trace
		path = np.zeros(T, dtype=int)
		path[-1] = np.argmax(V[-1])
		for t in range(T - 2, -1, -1):
			path[t] = bp[t + 1, path[t + 1]]
		return path


	def forward_backward(self, obs, return_log_likelihood=False):
		'''Calculate posterior state probabilities using the forward-backward algorithm.

		Parameters
		----------
		obs : np.ndarray, shape (T,)
		    Observed values for one genomic sequence.
		return_log_likelihood : bool, default False
		    Also return the sequence log-likelihood when True.

		Returns
		-------
		np.ndarray, shape (T, n_states)
		    Posterior probability of each state at each position.
		'''
		obs = np.asarray(obs, dtype=float)
		if obs.size == 0:
			posterior = np.empty((0, self.n_states), dtype=float)
			return (posterior, 0.0) if return_log_likelihood else posterior
		log_e = self._log_emission(obs)
		T = len(obs)
		S = self.n_states

		# CHAT: Add a standalone log-space forward-backward implementation for state confidence.
		forward = np.full((T, S), -np.inf)
		backward = np.zeros((T, S), dtype=float)
		forward[0] = self.log_pi + log_e[0]
		for t in range(1, T):
			forward[t] = log_e[t] + logsumexp(
				forward[t - 1, :, np.newaxis] + self.log_trans, axis=0
			)

		log_likelihood = logsumexp(forward[-1])
		for t in range(T - 2, -1, -1):
			backward[t] = logsumexp(
				self.log_trans + log_e[t + 1, np.newaxis, :] + backward[t + 1, np.newaxis, :], axis=1
			)

		log_posterior = forward + backward - log_likelihood
		posterior = np.exp(log_posterior)
		posterior /= posterior.sum(axis=1, keepdims=True)
		if return_log_likelihood:
			return posterior, log_likelihood
		return posterior


	@staticmethod
	def filter_states(cnv_states, cnv_matrix, indices=None, n_states=3, neutral_state=1, aggregation='mean',
					  gene_groups=None, min_amplitude=None, min_segment_genes=None, cell_support_threshold=0.5,
					  min_cell_fraction=None, posterior_probs=None, min_posterior=0.95, emission_means=None):
		'''Filter weak HMM segments using amplitude, length, cell consistency
		and optionally HMM posterior probabilities.

		Parameters
		----------
		cnv_states : np.ndarray
		    Rows x genes matrix of HMM states.
		cnv_matrix : np.ndarray
		    Cells x genes matrix of original CNV scores.
		indices : dict or None
		    Mapping between HMM rows and their corresponding cell indices.
		    If None, each HMM row corresponds to one cell.
		neutral_state : int, default 1
		    Index of the neutral HMM state.
		aggregation : {'mean', 'median'}, default 'mean'
		    Aggregation method used to calculate the group-level CNV profile.
		gene_groups : np.ndarray, default None
		    Genomic groups (e.g. chromosome arms). Prevents segments from
		    extending across genomic boundaries.
		min_amplitude : float, default None
		    Minimum directional CNV amplitude required to retain a segment,
		    as a fraction of the emmission mean.
		min_segment_genes : int, default 5
		    Minimum number of genes required to retain a segment.
		cell_support_threshold : float, default 0.5
		    Minimum per-cell segment amplitude considered evidence of an
		    alteration in the corresponding sign, as a fraction of the emmission mean.
		min_cell_fraction : float, default None
		    Minimum fraction of cells supporting an alteration.
		posterior_probs : np.ndarray or None
		    Optional HMM posterior probabilities, shape (n_rows, n_genes, n_states),
		    obtained using CNVHMM.forward_backward().
		min_posterior : float, default 0.5
		    Minimum average posterior probability of the assigned state required
		    to retain a segment, when posterior_probs is provided.
		emission_means : np.ndarray or None
		    Mean CNV score for each HMM state, used to determine alteration
		    sign. Defaults to the established 3-state or 6-state emissions.

		Returns
		-------
		np.ndarray
		    Filtered HMM state matrix.
		'''

		n_rows, n_genes = cnv_states.shape
		out_states = cnv_states.copy()

		if emission_means is None:
			emission_means = CNVHMM.default_means[n_states]
		else:
			emission_means = np.asarray(emission_means, dtype=float)

		# CHAT: Split segments at chromosome-arm boundaries, even when adjacent
		# genomic groups happen to have the same HMM state.
		if gene_groups is None:
			group_bounds = np.array([0, n_genes])
		else:
			gene_groups = np.asarray(gene_groups)
			group_bounds = np.r_[0, np.flatnonzero(gene_groups[1:] != gene_groups[:-1]) + 1, n_genes]

		# CHAT: Evaluate every segment independently within its own HMM group,
		# preserving cell-level information instead of pooling segment means.
		for i in range(n_rows):
			cell_idx = i if indices is None else indices[i]
			mat_i = np.asarray(cnv_matrix[cell_idx], dtype=float)
			if mat_i.ndim == 1:
				mat_i = mat_i[np.newaxis, :]

			states = cnv_states[i]
			for group_start, group_end in zip(group_bounds[:-1], group_bounds[1:]):
				group_states = states[group_start:group_end]
				changes = np.where(group_states[:-1] != group_states[1:])[0] + 1
				bounds = np.r_[0, changes, len(group_states)]

				for a, b in zip(bounds[:-1], bounds[1:]):
					start = group_start + a
					end = group_start + b
					length = end - start
					state = states[start]
					if state == neutral_state:
						continue

					# CHAT: Determine alteration sign from the emission means,
					# supporting both the 3-state and 6-state configurations.
					sign = np.sign(emission_means[state] - emission_means[neutral_state])
					if sign == 0:
						continue

					# CHAT: Calculate one segment score per cell, retaining the
					# distribution across cells to measure population consistency.
					cell_scores = np.mean(mat_i[:, start:end], axis=1)
					if aggregation == 'median':
						segment_score = np.median(cell_scores)
					else:
						segment_score = np.mean(cell_scores)

					# CHAT: Measure the fraction of cells showing a sufficiently
					# strong alteration in the expected sign.
					cell_support = np.mean(sign * cell_scores >= sign * emission_means[state] * cell_support_threshold)

					# CHAT: Require sufficient amplitude and cell consistency.
					# Short segments must provide stronger evidence to be retained.
					amplitude_ok = min_amplitude is None or sign * segment_score >= sign * min_amplitude * emission_means[state]
					consistency_ok = min_cell_fraction is None or cell_support >= min_cell_fraction
					length_ok = min_segment_genes is None or length >= min_segment_genes

					# CHAT: Optionally incorporate forward-backward posterior
					# probabilities as an additional confidence requirement.
					if posterior_probs is None:
						state_posterior = None
						posterior_ok = True
					else:
						state_posterior = np.mean(posterior_probs[i, start:end, state])
						posterior_ok = state_posterior >= min_posterior

					# CHAT: Retain long, sufficiently supported segments, or short
					# segments with particularly strong amplitude and cell support.
					keep = amplitude_ok and consistency_ok and length_ok and posterior_ok
					if not keep:
						out_states[i, start:end] = neutral_state

					logger.debug(
						f'Segment {i}:{start}-{end}, state={state}, length={length}, '
						f'amplitude={sign * segment_score:.3f}, cell_support={cell_support:.3f}, '
						f'state_posterior={state_posterior}, retained={keep}'
					)

		return out_states


	def fit(self, cnv_matrix, groups=None, threads=1, filter_states=True, **kwargs):
		cnv_matrix = np.asarray(cnv_matrix, dtype=float)
		# CHAT: Check gene-group length against the actual number of matrix columns.
		if self.gene_groups is not None and cnv_matrix.shape[1] != len(self.gene_groups):
			raise ValueError('gene_groups length must match the number of CNV matrix columns')

		if groups is None:  # Segment by single cell
			if threads <= 1:
				logger.info(f'    HMM Segmentation by cell using single thread')
				return _segment_worker(self, cnv_matrix, self.gene_groups_bounds, False), None
			chunks = np.array_split(cnv_matrix, threads, axis=0)
			logger.info(f'    HMM Segmentation by cell using {threads} threads')
			results = Parallel(n_jobs=threads)(
				delayed(_segment_worker)(self, chunk, self.gene_groups_bounds, False)
				for chunk in chunks
			)
			return np.vstack(results), None
		else:  # Segment by sample or subcluster
			uniq_groups = np.sort(np.unique(groups))
			idx_list = [np.where(groups == group)[0] for group in uniq_groups]
			threads = min(threads, len(idx_list))
			if threads <= 1:
				logger.info(f'    HMM Segmentation using single thread for {len(idx_list)} groups')
				results = [_segment_group_worker(self, cnv_matrix[idx, :], self.gene_groups_bounds, filter_states) for idx in idx_list]
			else:
				logger.info(f'    HMM Segmentation using {threads} threads for {len(idx_list)} groups')
				results = Parallel(n_jobs=threads)(
					delayed(_segment_group_worker)(self, cnv_matrix[idx, :], self.gene_groups_bounds, filter_states)
					for idx in idx_list
				)

			if filter_states:
				cnv_states = np.vstack([r[0] for r in results])
				posterior_probs = np.stack([r[1] for r in results], axis=0)
				logger.info(f'    Applying Bayesian Gaussian Mixture filter')
				indices = {i: np.where(groups == s)[0] for i, s in enumerate(uniq_groups)}
				cnv_states = self.filter_states(cnv_states, cnv_matrix, indices,
												posterior_probs=posterior_probs, **kwargs)
			else:
				cnv_states = np.vstack([r[0] for r in results])
			return cnv_states, uniq_groups


def _segment_group_worker(obj, mat, bounds, return_posterior=False):
	'''Run Viterbi and forward-backward on an aggregated group profile.'''
	if obj.aggregation == 'median':
		row = np.median(mat, axis=0)
	else:
		row = np.mean(mat, axis=0)
	if return_posterior:
		states = np.empty(row.shape, dtype=int)
		posterior = np.empty((len(row), obj.n_states), dtype=float)
		if bounds is None:
			return obj.viterbi(row), obj.forward_backward(row)
		for a, b in zip(bounds[:-1], bounds[1:]):
			states[a:b] = obj.viterbi(row[a:b])
			posterior[a:b] = obj.forward_backward(row[a:b])
		return states, posterior
	else:
		states = np.empty(row.shape, dtype=int)
		if bounds is None:
			return obj.viterbi(row)
		for a, b in zip(bounds[:-1], bounds[1:]):
			states[a:b] = obj.viterbi(row[a:b])
		return states


def _segment_worker(obj, mat, bounds, return_posterior=False):
	'''Run Viterbi and forward-backward independently for each cell.'''
	states = np.empty(mat.shape, dtype=int)
	if return_posterior:
		posterior = np.empty((mat.shape[0], mat.shape[1], obj.n_states), dtype=float)
		for i in range(mat.shape[0]):
			states[i], posterior[i] = _segment_group_worker(obj, mat[i:i+1, :], bounds, return_posterior)
		return states, posterior
	else:
		for i in range(mat.shape[0]):
			states[i] = _segment_group_worker(obj, mat[i:i+1, :], bounds, return_posterior)
		return states



### Tumor Subclusters

def _window_cnv_profiles(mat, gene_groups=None, window_size=30):
	'''Aggregate adjacent genes into genomic windows, preserving gene-group boundaries.'''
	mat = np.asarray(mat, dtype=float)
	n_genes = mat.shape[1]
	if gene_groups is not None:
		gene_groups = np.asarray(gene_groups)
		if gene_groups.ndim != 1 or len(gene_groups) != n_genes:
			raise ValueError('gene_groups must be one-dimensional and match the CNV matrix columns')
		if pd.isna(gene_groups).any():
			raise ValueError('gene_groups cannot contain missing values')
		group_bounds = np.r_[
			0, np.flatnonzero(gene_groups[1:] != gene_groups[:-1]) + 1, n_genes
		]
	else:
		group_bounds = np.array([0, n_genes], dtype=int)
	
	windows = []
	for a, b in zip(group_bounds[:-1], group_bounds[1:]):
		for start in range(a, b, window_size):
			end = min(start + window_size, b)
			windows.append(np.mean(mat[:, start:end], axis=1))
	return np.column_stack(windows)


def _cluster_features(mat, gene_groups=None, window_size=None, n_components=100):
	'''Create a compact genomic-window representation and normalize RMS distances.'''
	if window_size:
		mat = _window_cnv_profiles(mat, gene_groups=gene_groups, window_size=window_size)
	else:
		mat = mat
	max_components = min(n_components, mat.shape[0] - 1, mat.shape[1])
	if max_components >= 1 and max_components < mat.shape[1]:
		mat = PCA(n_components=max_components, svd_solver='randomized', random_state=42).fit_transform(mat)
	mat = mat / np.sqrt(mat.shape[1])
	return mat


def _cluster_worker(mat, cluster_threshold=0.05, gene_groups=None, window_size=None, n_components=100):
	'''AgglomerativeClustering on PCA-reduced genomic-window CNV profiles.'''
	if mat.shape[0] <= 1:
		return np.zeros(mat.shape[0], dtype=int)
	features = _cluster_features(
		mat, gene_groups=gene_groups, window_size=window_size, n_components=n_components
	)
	# features = mat / np.sqrt(mat.shape[1])
	model = AgglomerativeClustering(distance_threshold=cluster_threshold, n_clusters=None)
	return model.fit_predict(features)


def get_subclusters(cnv_states, groups=None, gene_groups=None, cluster_threshold=0.05,
				    window_size=30, n_components=100, threads=1):
	'''Cluster cells from CNV score profiles using a distance/density criterion.

	Parameters
	----------
	cnv_states : np.ndarray
	    Cells x genes matrix of CNV scores.
	groups : np.ndarray, default None
	    Optional sample/group labels; clustering is performed independently per group.
	gene_groups : np.ndarray, default None
	    Genomic grouping (e.g. chromosome arms) used to preserve boundaries in windows.
	cluster_threshold : float, default 0.05
	    distance_threshold argument for AgglomerativeClustering in RMS-scaled PCA/window feature space.
	window_size : int or None, default 30
	    Number of adjacent genes averaged into each genomic window.
	n_components : int, default 100
	    Maximum number of PCA components retained after genomic windowing.
	threads : int, default 1
	    Threads for parallelization by groups.

	Returns
	-------
	np.ndarray
	    Subcluster labels, with clustering performed independently per group.
	'''

	kwargs = {
		'cluster_threshold': cluster_threshold,
		'gene_groups': gene_groups,
		'window_size': window_size,
		'n_components': n_components
	}

	if groups is None:
		logger.info(f'    Agglomerative clustering using single group')
		return _cluster_worker(cnv_states, **kwargs)

	idx_list = [np.where(groups == group)[0] for group in sorted(np.unique(groups))]
	threads = min(threads, len(idx_list))
	if threads > 1:
		logger.info(f'    Agglomerative clustering using {threads} threads for {len(idx_list)} groups')
		results = Parallel(n_jobs=threads, prefer='threads')(
			delayed(_cluster_worker)(cnv_states[idx, :], **kwargs) for idx in idx_list
		)
	else:
		logger.info(f'    Agglomerative clustering using single thread for {len(idx_list)} groups')
		results = [_cluster_worker(cnv_states[idx, :], **kwargs) for idx in idx_list]

	subclusters = np.empty(cnv_states.shape[0], dtype=int)
	for idx, res in zip(idx_list, results):
		subclusters[idx] = res
	return subclusters


### Run Helper

def run_hmm(x, cell_order=None, gene_order=None, output_dir=None, hmm_by='subcluster',
			groups=None, expected_segment_length=100, cluster_threshold=0.5,
			bgm_filter=True, aggregation='mean', min_posterior=0.9, plot=True, threads=1):
	'''Run the HMM pipeline from a CNV matrix.

	Parameters
	----------
	x : :class:`MyObj` or numpy.ndarray
	    Input CNV object or matrix.
	cell_order : numpy.ndarray, default None
	    Order of cells to use for the analysis.
	gene_order : numpy.ndarray, default None
	    Order of genes to use for the analysis.
	output_dir : str or pathlib.Path or None, default None
	    Directory in which to save output files. If ``None``, outputs are
	    not saved to disk.
	hmm_by : {'subcluster', 'cell', 'sample'}, default 'subcluster'
	    Grouping level used for HMM analysis.
	bgm_filter : bool, default False
	    Whether to apply Bayesian Gaussian mixture filtering.
	groups : numpy.ndarray, default None
	    Groups to use for the analysis.
	plot : bool, default True
	    Whether to generate plots.
	threads : int, default 1
	    Number of threads for multithreaded processing.
	cluster_threshold : float, default 0.5
	    Distance threshold passed to the selected clustering algorithm.
	min_posterior : float, default 0.9
	    Minimum posterior probability of the HMM model to assign a non-neutral state.
	expected_segment_length : float, default 100
	    Expected HMM state duration in genes, used to derive transition probabilities.
	aggregation : {'mean', 'median'}, default 'mean'
	    Cell aggregation method for group-level HMM segmentation.
	'''

	if output_dir is not None:
		os.makedirs(output_dir, exist_ok=True)

	if cell_order is None or gene_order is None:
		if cell_order is None and gene_order is None and \
		   hasattr(x, 'cell_order') and hasattr(x, 'gene_order'):
			cell_order = x.cell_order
			gene_order = x.gene_order
			cnv_matrix = x.expr
		else:
			raise ValueError('Provide either a processed object as x or a '
							 'cnv matrix with cell_order and gene_order dataframes')
	else:
		cnv_matrix = x

	### Cell stratification
	ref_cells = cell_order['reference'].to_numpy().astype(bool)
	arms = gene_order['chr_arm'].to_numpy()
	# CHAT: Define this output for every hmm_by mode, including cell-level segmentation.
	subclusters_df = None
	sample_map = None
	if hmm_by == 'cell':
		logger.info(f'    HMM segmentation by single cell')
		subclusters = None
	else:
		subclusters = np.empty(len(ref_cells), dtype=object)
		if hmm_by == 'subcluster':
			logger.info(f'    HMM segmentation by subclusters')
			if groups is None:
				subclusters[ref_cells] = 'ref'
				subclusters[~ref_cells] = get_subclusters(
					cnv_matrix[~ref_cells, :], gene_groups=arms, cluster_threshold=cluster_threshold
				).astype(str)
			else:
				subclusters[ref_cells] = np.array([f'{g}_ref' for g in groups[ref_cells]], dtype=object)
				obs_res = get_subclusters(
					cnv_matrix[~ref_cells, :], groups=groups[~ref_cells], gene_groups=arms,
					cluster_threshold=cluster_threshold, threads=threads
				)
				subclusters[~ref_cells] = np.array([f'{g}_{r}' for g, r in zip(groups[~ref_cells], obs_res)], dtype=object)
		elif hmm_by == 'sample':
			logger.info(f'    HMM segmentation by sample')
			if groups is None:
				subclusters[ref_cells] = 'ref'
				subclusters[~ref_cells] = '0'
			else:
				subclusters[ref_cells] = np.array([f'{g}_ref' for g in groups[ref_cells]], dtype=object)
				subclusters[~ref_cells] = np.array([f'{g}_0' for g in groups[~ref_cells]], dtype=object)
		else:
			raise ValueError(f'Unrecogized HMM mode "{hmm_by}", hmm_by must be ["cell", "subcluster", "sample"]')

		if groups is None:
			subclusters_df = pd.DataFrame({'cell_name': cell_order['cell_name'], 'subcluster': subclusters})
		else:
			subclusters_df = pd.DataFrame({'cell_name': cell_order['cell_name'], 'subcluster': subclusters, 'sample': groups}, dtype=str)
			subclusters_df['subcluster_number'] = [c.removeprefix(f'{s}_') for c, s in zip(subclusters_df['subcluster'], subclusters_df['sample'])]
			sample_map = subclusters_df[['sample', 'subcluster']].drop_duplicates().set_index('subcluster')['sample'].to_dict()

		if hmm_by == 'subcluster' and output_dir is not None:
			subclusters_df.to_csv(os.path.join(output_dir, 'tumor_subclusters.tsv.gz'), index=False, sep='\t')

	### Cell segmentation
	logger.info(f'    Performing HMM segmentation...')
	HMM = CNVHMM(
		n_states=3, neutral_state=1, gene_groups=arms,
		expected_segment_length=expected_segment_length, aggregation=aggregation
	)
	cnv_states, uniq_subclusters = HMM.fit(
		cnv_matrix, groups=subclusters, threads=threads, filter_states=True,
		min_posterior=min_posterior, n_states=3, neutral_state=1
	)

	idx = cell_order['cell_name'].to_numpy() if hmm_by == 'cell' else uniq_subclusters
	cnv_states_df = pd.DataFrame(cnv_states, index=idx, columns=gene_order['gene'])

	if output_dir is not None:
		cnv_states_df.to_csv(os.path.join(output_dir, 'cnv_states.tsv.gz'), sep='\t')

		### Plotting
		if plot:
			states_filename = os.path.join(output_dir, 'cnv_states.png')
			logger.info(f'    CNV states plotting...')
			cluster_cells = 2 if hmm_by == 'cell' else False
			ref_rows = ref_cells if hmm_by == 'cell' else np.array([i.endswith('ref') for i in idx])
			sample_rows = groups if hmm_by == 'cell' or groups is None else [sample_map.get(s) for s in idx]
			subclusters_rows = idx if hmm_by == 'subcluster' else None
			if hmm_by == 'subcluster' and groups is not None:
				subclusters_rows = [c[len(s) + 1:] if c.startswith(s + '_') else c for c, s in zip(subclusters_rows, sample_rows)]
			utils.plot_cnv(cnv_states, ref_cells=ref_rows, regions=arms, vmin=0, vmax=2, vcenter=1, cmap='bwr',
						   output_file=states_filename, cluster_cells=cluster_cells, add_dendrogram=False,
						   header=False, threads=threads, Sample=sample_rows, Subcluster=subclusters_rows)
			logger.info(f'    Heatmap saved to {states_filename}')

	return cnv_states_df, subclusters_df
