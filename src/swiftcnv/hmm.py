import os
import logging
import numpy as np
import pandas as pd
from scipy.stats import norm, ks_2samp
from scipy.special import logsumexp
from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN
from sklearn.decomposition import PCA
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
				 gene_groups=None, aggregation='mean', emission_mode=None,
				 i3_pval=0.05, i3_use_ks=False, i3_n_rounds=100,
				 i3_max_cells=100, i3_ks_rounds=50, i3_random_state=42):
		if n_states not in [3, 6]:
			raise ValueError(f'Unsupported n_states "{n_states}", must be 3 or 6')
		self.n_states = n_states

		# Default to the observed-data i3 calibration for the 3-state model:
		# explicit emission parameters retain the previous fixed-parameter behavior
		if emission_mode is None:
			emission_mode = 'fixed' if emission_means is not None or emission_sds is not None or n_states == 6 else 'i3'
		if emission_mode not in ['fixed', 'i3']:
			raise ValueError('emission_mode must be either "fixed" or "i3"')
		if emission_mode == 'i3' and n_states != 3:
			raise ValueError('i3 emission calibration is currently implemented for 3 states only')
		self.emission_mode = emission_mode
		self.i3_pval = float(i3_pval)
		self.i3_use_ks = bool(i3_use_ks)
		self.i3_n_rounds = int(i3_n_rounds)
		self.i3_max_cells = int(i3_max_cells)
		self.i3_ks_rounds = int(i3_ks_rounds)
		self.i3_random_state = i3_random_state
		if not 0 < self.i3_pval < 1:
			raise ValueError('i3_pval must be between 0 and 1')
		if self.i3_n_rounds < 2 or self.i3_max_cells < 2 or self.i3_ks_rounds < 2:
			raise ValueError('i3 simulation round counts and i3_max_cells must be at least 2')
		self.i3_emission_trend_ = None
		self.last_emission_params = None
		self._i3_ks_cache = {}

		# Use the correct neutral-state index for each default emission scheme.
		if neutral_state is None:
			neutral_state = {3: 1, 6: 2}[n_states]
		if neutral_state < 0 or neutral_state >= n_states:
			raise ValueError('neutral_state must be a valid state index')
		self.neutral_state = neutral_state

		# Derive transition probabilities from an interpretable expected segment length.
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

		# Keep fixed emissions available as an explicit fallback and for i6.
		if emission_means is None:
			self.emission_means = self.default_means[n_states].copy()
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

		# Support missing gene groups and validate boundaries before segmentation.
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
				0, np.flatnonzero(self.gene_groups[1:] != self.gene_groups[:-1]) + 1, len(self.gene_groups)
			]

		if aggregation not in ['mean', 'median']:
			raise ValueError('aggregation must be either "mean" or "median"')
		self.aggregation = aggregation


	def _fit_i3_emission_trend(self, calibration_matrix, calibration_groups=None):
		'''Estimate neutral noise and its change with group size, following inferCNV i3.'''
		calibration_matrix = np.asarray(calibration_matrix, dtype=float)
		if calibration_matrix.ndim != 2 or calibration_matrix.shape[0] == 0:
			raise ValueError('calibration_matrix must be a non-empty cells x genes matrix')
		if not np.all(np.isfinite(calibration_matrix)):
			raise ValueError('calibration_matrix must contain only finite values')

		if calibration_groups is None:
			group_indices = [np.arange(calibration_matrix.shape[0])]
		else:
			calibration_groups = np.asarray(calibration_groups)
			if calibration_groups.ndim != 1 or len(calibration_groups) != calibration_matrix.shape[0]:
				raise ValueError('calibration_groups must have one label per calibration cell')
			group_indices = [np.flatnonzero(calibration_groups == group)
						 for group in np.unique(calibration_groups)]
			group_indices = [idx for idx in group_indices if len(idx)]

		mu = 0.0
		sigma = float(np.std(calibration_matrix, ddof=1))
		if not np.isfinite(sigma) or sigma <= 0:
			raise ValueError('Could not estimate a positive neutral emission SD from calibration_matrix')

		# Bootstrap gene/sample-specific group aggregates for cell counts 1..i3_max_cells.
		rng = np.random.default_rng(self.i3_random_state)
		sigma_by_n = np.empty(self.i3_max_cells, dtype=float)
		n_genes = calibration_matrix.shape[1]
		# Reuse randomly selected gene/sample vectors across cell-count values,
		# avoiding repeated extraction of large columns from the calibration matrix.
		sampled_sources = []
		for rep in range(self.i3_n_rounds):
			rows = group_indices[rng.integers(len(group_indices))]
			gene = rng.integers(n_genes)
			sampled_sources.append(calibration_matrix[rows, gene])
		for n_cells in range(1, self.i3_max_cells + 1):
			simulated_means = np.empty(self.i3_n_rounds, dtype=float)
			for rep, values in enumerate(sampled_sources):
				draw = values[rng.integers(len(values), size=n_cells)]
				if self.aggregation == 'median':
					simulated_means[rep] = np.median(draw)
				else:
					simulated_means[rep] = np.mean(draw)
			sigma_by_n[n_cells - 1] = max(np.std(simulated_means, ddof=1), sigma * 1e-8)

		# Fit the same log-log variance trend used by inferCNV for extrapolating beyond 100 cells.
		cell_grid = np.arange(1, self.i3_max_cells + 1, dtype=float)
		slope, intercept = np.polyfit(np.log(cell_grid), np.log(sigma_by_n), 1)
		self.i3_emission_trend_ = {
			'mu': mu, 'sigma': sigma, 'cell_grid': cell_grid,
			'sigma_by_n': sigma_by_n, 'slope': slope, 'intercept': intercept
		}
		return self.i3_emission_trend_


	def _i3_ks_delta(self, sigma, n_cells):
		'''Estimate the i3 alternative mean shift using a two-sample KS test.'''
		n_test = max(2, int(n_cells))
		if n_test in self._i3_ks_cache:
			return self._i3_ks_cache[n_test]
		rng = np.random.default_rng(self.i3_random_state + n_test)
		dev_grid = np.linspace(0.0, 6.0 * sigma, 31)
		mean_pvalues = np.empty(len(dev_grid), dtype=float)
		for j, dev in enumerate(dev_grid):
			pvalues = np.empty(self.i3_ks_rounds, dtype=float)
			for rep in range(self.i3_ks_rounds):
				null = rng.normal(0.0, sigma, n_test)
				alt = rng.normal(dev, sigma, n_test)
				pvalues[rep] = ks_2samp(null, alt, alternative='two-sided').pvalue
			mean_pvalues[j] = np.mean(pvalues)
		# Use monotone interpolation to find the shift producing the requested KS significance.
		mean_pvalues = np.minimum.accumulate(mean_pvalues)
		idx = np.flatnonzero(mean_pvalues <= self.i3_pval)
		if len(idx) == 0:
			self._i3_ks_cache[n_test] = float(dev_grid[-1])
			return self._i3_ks_cache[n_test]
		upper = idx[0]
		if upper == 0:
			delta = float(dev_grid[0])
		else:
			delta = float(np.interp(
				self.i3_pval,
				mean_pvalues[upper - 1:upper + 1][::-1],
				dev_grid[upper - 1:upper + 1][::-1]
			))
		self._i3_ks_cache[n_test] = delta
		return delta


	def _get_emission_params(self, n_cells, i3_trend=None):
		'''Return the emission means/SDs appropriate for a group size.'''
		if self.emission_mode == 'fixed':
			return self.emission_means, self.emission_sds

		trend = self.i3_emission_trend_ if i3_trend is None else i3_trend
		if trend is None:
			raise RuntimeError('i3 emission trend has not been fitted')
		# Use the fitted trend for n>1 (as inferCNV does), avoiding noisy
		# per-cell-count bootstrap estimates; retain the observed SD for n=1.
		if n_cells <= 1:
			sigma_n = trend['sigma']
		else:
			sigma_n = np.exp(trend['intercept'] + trend['slope'] * np.log(n_cells))
		if self.i3_use_ks:
			delta = self._i3_ks_delta(trend['sigma'], n_cells)
		else:
			# i3's Z option places the alternative means two tail quantiles apart.
			delta = 2.0 * abs(norm.ppf(self.i3_pval)) * sigma_n
		means = np.array([trend['mu'] - delta, trend['mu'], trend['mu'] + delta])
		sds = np.full(3, sigma_n, dtype=float)
		return means, sds


	def _log_emission(self, obs, emission_means=None, emission_sds=None):
		'''Return (T, n_states) log-emission probabilities.'''
		obs = np.asarray(obs, dtype=float)
		if obs.ndim != 1:
			raise ValueError('obs must be a one-dimensional array')
		if np.any(~np.isfinite(obs)):
			raise ValueError('obs must contain only finite values')
		means = self.emission_means if emission_means is None else np.asarray(emission_means, dtype=float)
		sds = self.emission_sds if emission_sds is None else np.asarray(emission_sds, dtype=float)
		return norm.logpdf(obs[:, np.newaxis], loc=means[np.newaxis, :], scale=sds[np.newaxis, :])


	def viterbi(self, obs, emission_means=None, emission_sds=None):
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
		log_e = self._log_emission(obs, emission_means, emission_sds)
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


	def forward_backward(self, obs, return_log_likelihood=False, emission_means=None, emission_sds=None):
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
		log_e = self._log_emission(obs, emission_means, emission_sds)
		T = len(obs)
		S = self.n_states

		# Add a standalone log-space forward-backward implementation for state confidence.
		forward = np.full((T, S), -np.inf)
		backward = np.zeros((T, S), dtype=float)
		forward[0] = self.log_pi + log_e[0]
		for t in range(1, T):
			forward[t] = log_e[t] + logsumexp(forward[t - 1, :, np.newaxis] + self.log_trans, axis=0)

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
		if emission_means.ndim == 2 and emission_means.shape[0] != n_rows:
			raise ValueError('2D emission_means must have one row per HMM profile')

		# Split segments at chromosome-arm boundaries
		if gene_groups is None:
			group_bounds = np.array([0, n_genes])
		else:
			gene_groups = np.asarray(gene_groups)
			group_bounds = np.r_[0, np.flatnonzero(gene_groups[1:] != gene_groups[:-1]) + 1, n_genes]

		# Evaluate every segment independently within its own HMM group
		for i in range(n_rows):
			row_emission_means = emission_means if emission_means.ndim == 1 else emission_means[i]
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

					sign = np.sign(row_emission_means[state] - row_emission_means[neutral_state])
					if sign == 0:
						continue

					cell_scores = np.mean(mat_i[:, start:end], axis=1)
					if aggregation == 'median':
						segment_score = np.median(cell_scores)
					else:
						segment_score = np.mean(cell_scores)

					cell_support = np.mean(
						sign * cell_scores >= sign * row_emission_means[state] * cell_support_threshold
					)

					amplitude_ok = (min_amplitude is None or
					sign * segment_score >= sign * min_amplitude * row_emission_means[state])
					consistency_ok = min_cell_fraction is None or cell_support >= min_cell_fraction
					length_ok = min_segment_genes is None or length >= min_segment_genes
					if posterior_probs is None:
						state_posterior = None
						posterior_ok = True
					else:
						state_posterior = np.mean(posterior_probs[i, start:end, state])
						posterior_ok = state_posterior >= min_posterior

					keep = amplitude_ok and consistency_ok and length_ok and posterior_ok
					if not keep:
						out_states[i, start:end] = neutral_state

					logger.info(
						f'Segment {i}:{start}-{end}, state={state}, length={length}, '
						f'amplitude={sign * segment_score:.3f}, cell_support={cell_support:.3f}, '
						f'state_posterior={state_posterior}, retained={keep}'
					)

		return out_states


	def fit(self, cnv_matrix, groups=None, threads=1, filter_states=True,
			calibration_matrix=None, calibration_groups=None, **kwargs):
		cnv_matrix = np.asarray(cnv_matrix, dtype=float)
		if self.gene_groups is not None and cnv_matrix.shape[1] != len(self.gene_groups):
			raise ValueError('gene_groups length must match the number of CNV matrix columns')

		# Calibrate i3 emissions once from tumor residual scores; each HMM group then
		# receives a group-size-specific mean/SD pair without mutating shared state.
		i3_trend = None
		if self.emission_mode == 'i3':
			if calibration_matrix is None:
				calibration_matrix = cnv_matrix
			i3_trend = self._fit_i3_emission_trend(calibration_matrix, calibration_groups)
			logger.info(
				f'    i3 neutral calibration: center={i3_trend["mu"]:.4f}, '
				f'sd={i3_trend["sigma"]:.4f}, p={self.i3_pval}, use_KS={self.i3_use_ks}'
			)

		self.last_emission_params = {}
		self._i3_ks_cache = {}
		if groups is None:  # Segment by single cell
			emission_means, emission_sds = self._get_emission_params(1, i3_trend)
			self.last_emission_params['cell'] = {
				'n_cells': 1, 'means': emission_means.copy(), 'sds': emission_sds.copy()
			}
			if threads <= 1:
				logger.info(f'    HMM Segmentation by cell using single thread')
				return _segment_worker(self, cnv_matrix, self.gene_groups_bounds, False, emission_means, emission_sds), None
			chunks = np.array_split(cnv_matrix, threads, axis=0)
			logger.info(f'    HMM Segmentation by cell using {threads} threads')
			results = Parallel(n_jobs=threads)(
				delayed(_segment_worker)(self, chunk, self.gene_groups_bounds, False, emission_means, emission_sds)
				for chunk in chunks
			)
			return np.vstack(results), None
		else:  # Segment by sample or subcluster
			uniq_groups = np.sort(np.unique(groups))
			idx_list = [np.where(groups == group)[0] for group in uniq_groups]
			threads = min(threads, len(idx_list))
			emission_params = [self._get_emission_params(len(idx), i3_trend) for idx in idx_list]
			for i, (mean, sd) in enumerate(emission_params):
				logger.debug(f'Group {i} ({uniq_groups[i]}) emission params: {mean=}, {sd=}')
			self.last_emission_params = {
				str(group): {'n_cells': len(idx), 'means': params[0].copy(), 'sds': params[1].copy()}
				for group, idx, params in zip(uniq_groups, idx_list, emission_params)
			}
			if threads <= 1:
				logger.info(f'    HMM Segmentation using single thread for {len(idx_list)} groups')
				results = [
					_segment_group_worker(self, cnv_matrix[idx, :], self.gene_groups_bounds, filter_states, params[0], params[1])
					for idx, params in zip(idx_list, emission_params)
				]
			else:
				logger.info(f'    HMM Segmentation using {threads} threads for {len(idx_list)} groups')
				results = Parallel(n_jobs=threads)(
					delayed(_segment_group_worker)(
						self, cnv_matrix[idx, :], self.gene_groups_bounds, filter_states, params[0], params[1]
					)
					for idx, params in zip(idx_list, emission_params)
				)

			if filter_states:
				cnv_states = np.vstack([r[0] for r in results])
				posterior_probs = np.stack([r[1] for r in results], axis=0)
				logger.info(f'    Applying posterior-based state filter')
				indices = {i: np.where(groups == s)[0] for i, s in enumerate(uniq_groups)}
				filter_emission_means = np.stack([params[0] for params in emission_params])
				cnv_states = self.filter_states(
					cnv_states, cnv_matrix, indices, posterior_probs=posterior_probs,
					emission_means=filter_emission_means, aggregation=self.aggregation,
					gene_groups=self.gene_groups, **kwargs
				)
			else:
				cnv_states = np.vstack(results)
			return cnv_states, uniq_groups


def _segment_group_worker(obj, mat, bounds, return_posterior=False,
						  emission_means=None, emission_sds=None):
	'''Run Viterbi and forward-backward on an aggregated group profile.'''
	if obj.aggregation == 'median':
		row = np.median(mat, axis=0)
	else:
		row = np.mean(mat, axis=0)
	if return_posterior:
		states = np.empty(row.shape, dtype=int)
		posterior = np.empty((len(row), obj.n_states), dtype=float)
		if bounds is None:
			return (
				obj.viterbi(row, emission_means, emission_sds),
				obj.forward_backward(row, emission_means=emission_means, emission_sds=emission_sds)
			)
		for a, b in zip(bounds[:-1], bounds[1:]):
			states[a:b] = obj.viterbi(row[a:b], emission_means, emission_sds)
			posterior[a:b] = obj.forward_backward(
				row[a:b], emission_means=emission_means, emission_sds=emission_sds
			)
		return states, posterior
	else:
		states = np.empty(row.shape, dtype=int)
		if bounds is None:
			return obj.viterbi(row, emission_means, emission_sds)
		for a, b in zip(bounds[:-1], bounds[1:]):
			states[a:b] = obj.viterbi(row[a:b], emission_means, emission_sds)
		return states


def _segment_worker(obj, mat, bounds, return_posterior=False,
				   emission_means=None, emission_sds=None):
	'''Run Viterbi and forward-backward independently for each cell.'''
	states = np.empty(mat.shape, dtype=int)
	if return_posterior:
		posterior = np.empty((mat.shape[0], mat.shape[1], obj.n_states), dtype=float)
		for i in range(mat.shape[0]):
			states[i], posterior[i] = _segment_group_worker(
				obj, mat[i:i+1, :], bounds, True, emission_means, emission_sds
			)
		return states, posterior
	else:
		for i in range(mat.shape[0]):
			states[i] = _segment_group_worker(
				obj, mat[i:i+1, :], bounds, False, emission_means, emission_sds
			)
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
			bgm_filter=True, aggregation='mean', min_posterior=0.9,
			emission_mode='i3', i3_pval=0.05, i3_use_ks=False,
			i3_n_rounds=100, i3_max_cells=100, i3_ks_rounds=100,
			plot=True, threads=1):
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
	bgm_filter : bool, default True
	    Legacy parameter name; controls posterior-based segment filtering.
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
	emission_mode : {'i3', 'fixed'}, default 'i3'
	    Emission calibration method. i3 adapts emissions to group size.
	i3_pval : float, default 0.05
	    Significance level used to position i3 loss/gain emission means.
	i3_use_ks : bool, default False
	    Use the inferCNV/HoneyBADGER-style KS separation instead of Z separation.
	i3_n_rounds : int, default 100
	    Bootstrap replicates per simulated cell count for the i3 variance trend.
	i3_max_cells : int, default 100
	    Largest cell count used to estimate the i3 variance trend. Larger groups
	    use log-log trend extrapolation.
	i3_ks_rounds : int, default 100
	    Monte Carlo replicates per shift in the optional KS calibration.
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
		expected_segment_length=expected_segment_length, aggregation=aggregation,
		emission_mode=emission_mode, i3_pval=i3_pval, i3_use_ks=i3_use_ks,
		i3_n_rounds=i3_n_rounds, i3_max_cells=i3_max_cells, i3_ks_rounds=i3_ks_rounds
	)
	calibration_matrix = cnv_matrix[~ref_cells, :]
	calibration_groups = None if groups is None else np.asarray(groups)[~ref_cells]
	cnv_states, uniq_subclusters = HMM.fit(
		cnv_matrix, groups=subclusters, threads=threads, filter_states=bgm_filter,
		calibration_matrix=calibration_matrix, calibration_groups=calibration_groups,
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
