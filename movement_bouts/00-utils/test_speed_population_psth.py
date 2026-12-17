"""Speed boundaries and equal-neuron averaging in the population PSTH notebook."""

import contextlib
import io
import json
from pathlib import Path
import pickle
import unittest
from unittest.mock import mock_open, patch

import numpy as np
import pandas as pd


NOTEBOOK = json.loads((Path(__file__).resolve().parents[1] / '03-pooled-bouts-analyses' / 'early_speed_population_psth.ipynb').read_text(encoding='utf-8'))
SOURCES = [''.join(c['source']) for c in NOTEBOOK['cells'] if c['cell_type'] == 'code']
SOURCES_BY_ID = {cell['id']: ''.join(cell['source']) for cell in NOTEBOOK['cells']
                 if cell['cell_type'] == 'code'}


class SpeedPopulationPsthTests(unittest.TestCase):
    def load(self, bouts, sessions, feature='early_mean_speed'):
        scope = {}
        exec(SOURCES[0], scope)
        scope['GROUP_FEATURE'] = feature
        scope['display'] = lambda *args: None
        with patch('pandas.read_pickle', side_effect=[bouts, sessions]), patch.object(
            Path, 'read_text', return_value=json.dumps({'DT': .1, 'EARLY_SPEED_WINDOW_S': 1.})
        ), contextlib.redirect_stdout(io.StringIO()):
            exec(SOURCES[1], scope)
        return scope

    def test_boundaries_are_half_open_and_missing_or_negative_speeds_are_excluded(self):
        speed = [0, .499, .5, .999, 1, 1.499, 1.5, 1.999, 2, 2.999,
                 3, 3.999, 4, 5.999, 6, 9.999, 10, 30, np.nan, -1, np.inf]
        bouts = pd.DataFrame({'idx': 0, 'condition': 0, 'early_mean_speed': speed}, index=np.arange(101, 122))
        sessions = pd.DataFrame({'feature_file': ['sample_feature_ss']})
        scope = self.load(bouts, sessions)
        self.assertEqual(scope['bouts'].index.tolist(), list(range(101, 119)))
        self.assertEqual(scope['bouts']['speed_group'].tolist(), np.repeat(np.arange(9), 2).tolist())

    def test_peak_speed_selection_and_latency_boundaries(self):
        sessions = pd.DataFrame({'feature_file': ['sample_feature_ss']})
        bouts = pd.DataFrame({'idx': 0, 'condition': 0,
                              'early_mean_speed': [20.] * 8,
                              'peak_speed': [0, .5, 2, 10, 30, np.nan, -1, np.inf],
                              'peak_speed_latency_s': [0, .099, .1, .999, 1., np.nan, -1, np.inf]})
        peak = self.load(bouts, sessions, 'peak_speed')
        self.assertEqual(peak['bouts']['speed_group'].tolist(), [0, 1, 4, 8, 8])
        latency = self.load(bouts, sessions, 'peak_speed_latency_s')
        self.assertEqual(latency['bouts']['speed_group'].tolist(), [0, 0, 1, 9, 10])
        self.assertEqual(latency['feature_label'], 'Time to early peak speed (s)')
        with self.assertRaisesRegex(ValueError, 'GROUP_FEATURE'):
            self.load(bouts, sessions, 'unknown')

    def test_population_weights_neurons_equally_and_reports_neural_bounds(self, feature='early_mean_speed'):
        bouts = pd.DataFrame({
            'idx': [0, 0, 0, 0, 1, 1], 'condition': [0, 0, 1, 0, 0, 1],
            'onset_bin': [3, 10, 16, 0, 3, 16],
            'early_mean_speed': [.5, .5, 2., .1, .5, 2.],
        }, index=[17, 4, 93, 28, 117, 193])
        sessions = pd.DataFrame({'feature_file': ['sample_feature_ss'] * 2,
                                 'session': [0, 1], 'n_bins': [20, 20]})
        if feature != 'early_mean_speed':
            bouts[feature] = bouts['early_mean_speed']
            if feature == 'peak_speed_latency_s':
                # Match the original group IDs with actual latency-scale values.
                bouts[feature] = bouts[feature].map({.5: .15, 2.: .45, .1: .05})
            bouts['early_mean_speed'] = 30.  # Detect accidental fallback to mean speed.
        scope = self.load(bouts, sessions, feature)
        scope.update(WINDOW_S=(-.2, .4), DISPLAY_WINDOW_S=(-.2, .4),
                     BASELINE_WINDOW_S=(-.2, 0), BIN_WIDTH_S=.1, SMOOTHING_SIGMA_S=0)
        a, b = np.zeros((2, 20)), np.zeros((1, 20))
        a[:, 3] = [1, 3]
        a[:, 10] = [1, 3]
        a[:, 16] = [2, 4]
        b[:, 3] = 9
        b[:, 16] = 5
        with patch.object(Path, 'open', mock_open()), patch.object(
            pickle, 'load', side_effect=[[a, b], [['a0', 'a1'], ['b0']]]
        ), contextlib.redirect_stdout(io.StringIO()):
            exec(SOURCES[2], scope)
        tracking = scope['speed_population_psths'][(0, 1)]
        playback = scope['speed_population_psths'][(1, 4)]
        np.testing.assert_allclose(tracking.iloc[:, 2], [10, 30, 90])
        self.assertAlmostEqual(tracking.iloc[:, 2].mean(), 130 / 3)
        np.testing.assert_allclose(playback.iloc[:, 2], [20, 40, 50])
        self.assertEqual(tracking.index.names, ['idx', 'neuron_id'])
        counts = scope['population_counts']
        self.assertEqual(counts.loc[(0, 1), 'n_bouts'], 3)
        self.assertEqual(counts.loc[(0, 1), 'n_units'], 3)
        self.assertEqual(counts.loc[(0, 1), 'n_sessions'], 2)
        self.assertEqual(counts.loc[(0, 0), 'n_excluded'], 1)
        self.assertTrue(scope['speed_population_psths'][(0, 0)].empty)
        with contextlib.redirect_stdout(io.StringIO()), patch('matplotlib.pyplot.show'):
            exec(SOURCES[3], scope)
        scope['plt'].close(scope['fig'])
        tracking_bins = scope['binned_neuron_psths'][(0, 1)]
        np.testing.assert_allclose(tracking_bins.iloc[:, 2], [10, 30, 90])
        self.assertTrue(tracking_bins.index.equals(tracking.index))
        with contextlib.redirect_stdout(io.StringIO()), patch('matplotlib.pyplot.show'):
            exec(SOURCES[4], scope)
            exec(SOURCES[5], scope)
        self.assertAlmostEqual(scope['bin_means'][0][1, 2], 130 / 3)
        expected_sem = np.std([10, 30, 90], ddof=1) / np.sqrt(3)
        self.assertAlmostEqual(scope['bin_sems'][0][1, 2], expected_sem)
        self.assertIs(scope['axes_heatmap'][0].images[0].norm, scope['axes_heatmap'][1].images[0].norm)
        self.assertEqual(scope['bin_starts'][2], 0)
        self.assertTrue(np.isnan(scope['bin_means'][0][0]).all())
        self.assertEqual(set(scope['binned_summary']['group_feature']), {feature})
        self.assertEqual(scope['axes_heatmap'][0].get_ylabel(), scope['feature_label'])
        for interval in [0, len(scope['bin_starts']) - 1]:
            fig, axes = scope['plot_speed_interval'](interval)
            self.assertTrue(axes[0].get_shared_y_axes().joined(axes[0], axes[1]))
            scope['plt'].close(fig)
        with contextlib.redirect_stdout(io.StringIO()), patch('pickle.load') as disk_read:
            exec(SOURCES[6], scope)
            scope['interval_slider'].value = len(scope['bin_starts']) - 1
            disk_read.assert_not_called()
        scope['interval_slider'].close()
        scope['interval_output'].close()
        scope['plt'].close('all')
        self.population_scope = scope

    def test_neuron_type_split_preserves_ids_weights_counts_and_missing_labels(self):
        self.test_population_weights_neurons_equally_and_reports_neural_bounds()
        scope = self.population_scope
        classifications = pd.DataFrame({'neuron_idx': ['a0', 'a1'], 'cluster_encoding': [0, 0]})
        with patch('pandas.read_pickle', return_value=classifications), contextlib.redirect_stdout(io.StringIO()):
            exec(SOURCES[7], scope)
        motor = scope['type_population_psths'][('Motor', 0, 1)]
        self.assertEqual(motor.index.tolist(), [(0, 'a0'), (0, 'a1')])
        np.testing.assert_allclose(motor.iloc[:, 2], [10, 30])
        self.assertEqual(scope['unclassified_units'].tolist(), [(1, 'b0')])
        self.assertEqual(scope['neuron_type_inventory'].loc['None', 'n_units'], 0)
        count = scope['type_population_counts'].loc[('Motor', 0, 1)]
        self.assertEqual(count.to_dict(), dict(n_units=2, n_bouts=2, n_sessions=1, n_excluded=0))
        self.assertEqual(scope['type_population_counts'].loc[('Motor', 0, 0), 'n_excluded'], 1)
        self.assertEqual(scope['type_population_counts'].loc[('None', 0, 1), 'n_bouts'], 0)
        coverage = scope['neuron_type_coverage']
        self.assertTrue((coverage[['Motor', 'Sensory', 'Sensorimotor', 'None', 'unclassified_excluded']].sum(axis=1)
                         == coverage['total_units']).all())
        with patch('pickle.load') as recording_read, patch('pandas.read_pickle') as classification_read, patch('matplotlib.pyplot.show'):
            exec(SOURCES[8], scope)
            recording_read.assert_not_called()
            classification_read.assert_not_called()
        summary = scope['type_psth_summary']
        result = summary.loc[summary['neuron_type'].eq('Motor') & summary['condition'].eq(0)
                             & summary['speed_group'].eq(1) & np.isclose(summary['time_s'], .05)].iloc[0]
        self.assertEqual(result['mean_rate'], 20.)
        self.assertAlmostEqual(result['sem_rate'], 10.)
        self.assertTrue(summary.loc[summary['neuron_type'].eq('None'), 'mean_rate'].isna().all())
        axes = scope['axes_by_type']
        self.assertEqual(axes.shape, (4, 2))
        self.assertTrue(axes[0, 0].get_shared_y_axes().joined(axes[0, 0], axes[-1, -1]))
        scope['plt'].close('all')
        # A real assigned None must remain distinct from the unmatched b0 ID.
        classifications.loc[1, 'cluster_encoding'] = 3
        with patch('pandas.read_pickle', return_value=classifications), contextlib.redirect_stdout(io.StringIO()):
            exec(SOURCES[7], scope)
        self.assertEqual(scope['type_population_psths'][('None', 0, 1)].index.tolist(), [(0, 'a1')])
        for invalid in [pd.concat([classifications, classifications.iloc[:1]]),
                        classifications.assign(cluster_encoding=[0, 7])]:
            with patch('pandas.read_pickle', return_value=invalid), self.assertRaises(ValueError):
                exec(SOURCES[7], scope)

    def test_peak_speed_plots_and_selector(self):
        self.test_population_weights_neurons_equally_and_reports_neural_bounds('peak_speed')

    def test_experience_split_uses_source_sessions_and_cached_equal_unit_means(self):
        # Include both cohort boundaries, later sessions, noncontiguous saved IDs,
        # and unequal unit counts. ID suffixes deliberately disagree with metadata.
        scope = {}
        exec(SOURCES[0], scope)
        indices = pd.Index([10, 20, 30, 40, 50, 60])
        sessions = pd.DataFrame({
            'session': [0, 5, 6, 11, 12, 15],
            'animal': ['sample'] * 6, 'headstage': [0] * 6,
        }, index=indices)
        unit_index = pd.MultiIndex.from_tuples([
            (10, 'SESSION_99_a'), (10, 'SESSION_99_b'), (20, 'SESSION_99_c'),
            (30, 'SESSION_00_d'), (40, 'SESSION_00_e'),
            (50, 'SESSION_00_f'), (60, 'SESSION_00_g'),
        ], names=['idx', 'neuron_id'])
        centers = np.array([-.05, .05])
        table = pd.DataFrame(np.repeat(np.array([1, 3, 5, 7, 9, 100, 200])[:, None], 2, axis=1),
                             index=unit_index, columns=centers)
        cached = {(condition, group): table.copy() if group == 1 else table.iloc[:0].copy()
                  for condition in (0, 1) for group in range(2)}
        session_counts = pd.DataFrame([
            dict(idx=idx, condition=condition, speed_group=group,
                 n_bouts=(row + 2) if group == 1 else 0,
                 n_excluded=int(group == 0 and idx in (10, 30)))
            for row, idx in enumerate(indices) for condition in (0, 1) for group in range(2)
        ])
        scope.update(
            session_info=sessions, indices=indices, recorded_units=unit_index,
            session_counts=session_counts, speed_population_psths=cached,
            centers=centers, speed_labels=['0-1', '>=1'], feature_label='Early mean speed',
            DISPLAY_WINDOW_S=(-.1, .1), display=lambda *args: None,
            settings=dict(baseline_window_s=(-1., -.7), smoothing_sigma_s=.01),
        )
        with patch('pickle.load') as recording_read, patch('pandas.read_pickle') as table_read, \
                patch('matplotlib.pyplot.show'), contextlib.redirect_stdout(io.StringIO()):
            exec(SOURCES_BY_ID['experience-membership'], scope)
            exec(SOURCES_BY_ID['experience-psth'], scope)
            recording_read.assert_not_called()
            table_read.assert_not_called()
        counts = scope['experience_population_counts']
        self.assertEqual(counts.loc[('Naive', 0, 1)].to_dict(),
                         dict(n_units=3, n_bouts=5, n_sessions=2, n_excluded=0))
        self.assertEqual(counts.loc[('Experienced', 0, 1)].to_dict(),
                         dict(n_units=2, n_bouts=9, n_sessions=2, n_excluded=0))
        self.assertEqual(counts.loc[('Naive', 0, 0), 'n_excluded'], 1)
        self.assertEqual(counts.loc[('Experienced', 0, 0), 'n_excluded'], 1)
        self.assertEqual(scope['experience_excluded_sessions'].index.tolist(), [50, 60])
        self.assertEqual(scope['experience_population_psths'][('Naive', 0, 1)].index.tolist(),
                         unit_index[:3].tolist())
        summary = scope['experience_psth_summary'].query('condition == 0 and speed_group == 1')
        naive = summary.loc[summary['experience'].eq('Naive')].iloc[0]
        experienced = summary.loc[summary['experience'].eq('Experienced')].iloc[0]
        self.assertEqual(naive['mean_rate'], 3.)
        self.assertAlmostEqual(naive['sem_rate'], 2 / np.sqrt(3))
        self.assertEqual(experienced['mean_rate'], 8.)
        self.assertEqual(experienced['sem_rate'], 1.)
        self.assertTrue(scope['experience_psth_summary'].query('speed_group == 0')['mean_rate'].isna().all())
        axes = scope['axes_experience']
        self.assertEqual(axes.shape, (2, 2))
        self.assertTrue(axes[0, 0].get_shared_y_axes().joined(axes[0, 0], axes[1, 1]))
        np.testing.assert_allclose(axes[0, 0].lines[1].get_color(), axes[1, 1].lines[1].get_color())
        scope['plt'].close('all')
        # Count-based bins deliberately differ from the smoothed/native traces.
        scope.update(
            binned_neuron_psths={key: value * [1, 2] for key, value in cached.items()},
            quant_edges=np.array([-.1, 0, .1]), quant_centers=centers,
            quant_settings=dict(bin_width_s=.1, baseline_window_s=(-1., -.7)),
        )
        with patch('pickle.load') as recording_read, patch('pandas.read_pickle') as table_read, \
                patch('matplotlib.pyplot.show'), contextlib.redirect_stdout(io.StringIO()):
            exec(SOURCES_BY_ID['experience-binned-summary'], scope)
            exec(SOURCES_BY_ID['experience-all-bin-pairs'], scope)
            recording_read.assert_not_called()
            table_read.assert_not_called()
        changes = scope['experience_change_summary']
        tracking = changes.query('condition == 0 and speed_group == 1').sort_values('bin_start_s')
        np.testing.assert_allclose(tracking['naive_mean_rate'], [3, 6])
        np.testing.assert_allclose(tracking['experienced_mean_rate'], [8, 16])
        np.testing.assert_allclose(tracking['change_hz'], [5, 10])
        self.assertTrue(changes.query('speed_group == 0')['change_hz'].isna().all())
        np.testing.assert_allclose(tracking['experienced_sem_rate'], [1, 2])
        self.assertTrue((tracking['naive_n_units'] == 3).all())
        self.assertTrue((tracking['experienced_n_bouts'] == 9).all())
        pair_axes = scope['axes_experience_pairs']
        self.assertTrue(pair_axes[0].get_shared_y_axes().joined(pair_axes[0], pair_axes[1]))
        segments = [line for line in pair_axes[0].lines
                    if line.get_alpha() == .85 and np.isfinite(line.get_ydata()).all()]
        self.assertEqual(len(segments), 2)
        for line, time, values in zip(segments, centers, ([3, 8], [6, 16])):
            np.testing.assert_allclose(line.get_xdata(), [time - .022, time + .022])
            np.testing.assert_allclose(line.get_ydata(), values)
        scope['plt'].close('all')
        # Only complete count bins are shown, even if the display cuts a bin.
        scope['DISPLAY_WINDOW_S'] = (-.075, .1)
        exec(SOURCES_BY_ID['experience-binned-summary'], scope)
        self.assertEqual(set(scope['experience_change_summary']['bin_start_s']), {0})
        # A session subset with no experienced units must still render both rows.
        scope['indices'] = pd.Index([10, 20, 50, 60])
        with contextlib.redirect_stdout(io.StringIO()), patch('matplotlib.pyplot.show'):
            exec(SOURCES_BY_ID['experience-membership'], scope)
            exec(SOURCES_BY_ID['experience-psth'], scope)
            exec(SOURCES_BY_ID['experience-binned-summary'], scope)
            exec(SOURCES_BY_ID['experience-all-bin-pairs'], scope)
        empty_counts = scope['experience_population_counts'].loc['Experienced']
        self.assertTrue((empty_counts == 0).all().all())
        self.assertTrue(scope['axes_experience'][1, 0].texts)
        self.assertTrue(scope['experience_change_summary']['experienced_mean_rate'].isna().all())
        self.assertTrue(scope['experience_change_summary']['change_hz'].isna().all())
        scope['plt'].close('all')

    def test_peak_latency_plots_and_selector(self):
        self.test_population_weights_neurons_equally_and_reports_neural_bounds('peak_speed_latency_s')

    def test_100ms_quantification_uses_unsmoothed_counts(self):
        bouts = pd.DataFrame({'idx': [0], 'condition': [0], 'onset_bin': [30],
                               'early_mean_speed': [.6]}, index=[17])
        sessions = pd.DataFrame({'feature_file': ['sample_feature_ss'], 'session': [0], 'n_bins': [100]})
        scope = self.load(bouts, sessions)
        scope.update(DT=.01, WINDOW_S=(-.2, .4), DISPLAY_WINDOW_S=(-.2, .4),
                     BASELINE_WINDOW_S=(-.2, 0), BIN_WIDTH_S=.01, SMOOTHING_SIGMA_S=.03)
        recording = np.zeros((1, 100))
        recording[0, 30] = 1
        with patch.object(Path, 'open', mock_open()), patch.object(
            pickle, 'load', side_effect=[[recording], [['unit0']]]
        ), contextlib.redirect_stdout(io.StringIO()):
            exec(SOURCES[2], scope)
        # One spike in the first 100 ms gives exactly 10 spikes/s. Symmetric
        # smoothing would move part of this impulse into the preceding interval.
        bins = scope['binned_neuron_psths'][(0, 1)]
        self.assertEqual(bins.iloc[0, 2], 10.)
        self.assertEqual(bins.iloc[0, 1], 0.)
        native = scope['speed_population_psths'][(0, 1)]
        visible = (native.columns >= 0) & (native.columns < .1)
        self.assertLess(native.loc[:, visible].mean(axis=1).iloc[0], 9.)


if __name__ == '__main__':
    unittest.main()
