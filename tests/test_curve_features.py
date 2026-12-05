import importlib
import json
import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rubinscssl.curve_features import (
    make_matched_curve_pair,
    prepare_matched_curve_inputs,
    matched_curve_samples,
    mock_pairwise_delays,
    mock_delay_percentiles,
    mock_catastrophic_fraction,
    _curve_arrays,
    _finite_float,
    _nullable_bool,
    _summarize_curve,
    build_light_curve_feature_table_from_lcs,
    flatten_baseline_results,
    add_population_derived_columns,
    build_population_analysis_tables,
    summarize_band_performance,
    binary_feature_correlations,
    continuous_error_correlations,
    classify_mock_measurement_success,
    add_estimator_agreement,
    _as_float,
    _flatten_mock_row,
    build_mock_measurement_table,
    save_successful_time_delay_systems,
)


@pytest.mark.parametrize('values', [[], [1.], [1., 2., 2., 5.]])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_curve_sampling_reuses_median_spacing(values, dtype, monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.curve_features as features
    from tdpy.statistics import median_spacing

    times = np.array(values, dtype=dtype)  # [day]
    original = times.copy()
    monkeypatch.setattr(features, 'median_spacing', lambda samples: np.median(np.diff(samples)))
    expected = features.curve_sampling_diagnostics(times)
    shared = Mock(wraps=median_spacing)
    monkeypatch.setattr(features, 'median_spacing', shared)
    actual = features.curve_sampling_diagnostics(times)
    np.testing.assert_equal(actual, expected)
    assert [type(value) for value in actual] == [type(value) for value in expected]
    assert shared.call_count == int(len(times) >= 2)
    np.testing.assert_array_equal(times, original)


@pytest.mark.parametrize('size, delay_index', [(4, 2), (8, 6)])
@pytest.mark.parametrize('index_type', [int, np.int64, np.uint64])
def test_gaussn_delay_index_is_explicit_for_each_model(monkeypatch, size, delay_index, index_type):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_delay_index_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    samples = np.full((3, size), 90.)
    samples[:, delay_index] = [8., 10., 14.]
    results = SimpleNamespace(samples=samples, importance_weights=lambda: [1., 3., 6.])
    sampler = SimpleNamespace(results=results)
    with pytest.raises(ValueError, match='delay_index must be specified'):
        module.summarize_delay_posterior(sampler, 10., module.DegradationConfig())
    fit = Mock()
    with pytest.raises(ValueError, match='delay_index must be specified'):
        module.run_degradation_experiment({}, {}, fit, module.DegradationConfig())
    fit.assert_not_called()
    summary = module.summarize_delay_posterior(sampler, 10., module.DegradationConfig(delay_index=index_type(delay_index)))
    assert summary['delay_mean_days'] == pytest.approx(12.2)
    for invalid_index in (True, -1, size, 1.5):
        with pytest.raises(ValueError, match='delay_index must identify'):
            module.summarize_delay_posterior(sampler, 10., module.DegradationConfig(delay_index=invalid_index))


def test_gaussn_helper_imports_and_summarizes_without_gaussn():
    import os
    from pathlib import Path
    import subprocess
    import sys

    pytest.importorskip('dynesty')
    code = '''
import builtins
from types import SimpleNamespace
import numpy as np
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] == 'gaussn':
        raise AssertionError('The callback helper must not import GausSN')
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from rubinscssl.gaussn_utils import DegradationConfig, summarize_delay_posterior
samples = np.zeros((3, 3))
samples[:, 2] = [8., 10., 14.]
sampler = SimpleNamespace(results=SimpleNamespace(samples=samples, importance_weights=lambda: [1., 3., 6.]))
summary = summarize_delay_posterior(sampler, 10., DegradationConfig(delay_index=2))
assert np.isclose(summary['delay_mean_days'], 12.2)
'''
    environment = os.environ.copy()
    source = str(Path(__file__).parents[1] / 'src')
    environment['PYTHONPATH'] = os.pathsep.join(filter(None, (source, environment.get('PYTHONPATH'))))
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=environment)
    assert result.returncode == 0, result.stderr


def test_gaussn_native_capped_degradation():
    pytest.importorskip('jax')
    gausSN = pytest.importorskip('gaussn.gausSN')
    from astropy.table import Table
    from gaussn import kernels, lensingmodels, meanfuncs
    from rubinscssl.gaussn_utils import DegradationConfig, run_degradation_experiment

    times = np.linspace(0., 70., 8)  # [day]
    delay = 8.  # [day]
    brightness = lambda time: .6 * np.exp(-((time - 35.) / 18.)**2) + .1
    rng = np.random.default_rng(42)
    flux = np.r_[brightness(times), .8 * brightness(times - delay)] + rng.normal(0., .03, 16)
    table = Table({'time': np.r_[times, times], 'flux': flux, 'fluxerr': np.full(16, .03),
                   'band': ['lsstr'] * 16, 'image': ['image_1'] * 8 + ['image_2'] * 8})
    original = table.copy(copy_data=True)
    calls = []

    def prior(unit):
        return np.array([unit[0], unit[1] * 30 + 10, unit[2] * 60, unit[3] * .9 + .1])

    def fit(data, seed):
        calls.append(len(data))
        model = gausSN.GP(kernels.ExpSquaredKernel([.5, 20]), meanfuncs.UniformMean([0]),
                          lensingmodels.ConstantMagnification([0, 1]))
        return model.optimize_parameters(
            x=data['time'], y=data['flux'], yerr=data['fluxerr'], band=data['band'], image=data['image'],
            fix_mean_params=True, method='dynesty', ptform=prior,
            sampler_kwargs={'sample': 'unif', 'nlive': 40, 'rstate': np.random.default_rng(seed)},
            run_sampler_kwargs={'maxcall': 250, 'print_progress': False},
        )

    with pytest.warns(UserWarning, match='stopped short'):
        result = run_degradation_experiment({'synthetic': table}, {'synthetic': delay}, fit,
                                            DegradationConfig(delay_index=2, n_paths=1, max_removed_groups=1))
    assert calls == [16, 14]
    assert result['fit_success'].all() and np.isfinite(result['posterior_ess']).all()
    assert table.colnames == original.colnames
    for column in table.colnames:
        np.testing.assert_array_equal(table[column], original[column])


def test_synthetic_gaussn_notebook_runs_in_fresh_kernel(tmp_path):
    import base64
    from io import BytesIO
    from pathlib import Path
    import sys
    from PIL import Image
    from tdpy.verbosity import print

    pytest.importorskip('jax')
    pytest.importorskip('gaussn.gausSN')
    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec

    path = Path(__file__).parents[1] / 'examples' / 'synthetic_gaussn_degradation.ipynb'
    print(f'Reading from {path}...')
    original = path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    assert all(cell.metadata['id'] == cell.id and cell.metadata['language'] for cell in notebook.cells)
    assert all(not cell.get('outputs') for cell in notebook.cells)
    notebook.cells.append(nbformat.v4.new_code_cell(
        "assert len(results) == 8 and results['fit_success'].all()\n"
        "assert np.array_equal(results['n_remaining'], [16, 14, 12, 10, 16, 14, 12, 10])\n"
        "assert np.array_equal(results['reused_baseline'], [True, False, False, False, True, False, False, False])\n"
        "for index, image in enumerate(('image_1', 'image_2')):\n"
        "    rows = light_curve[light_curve['image'] == image]\n"
        "    marker = axes[0].containers[index].lines[0]\n"
        "    np.testing.assert_array_equal(marker.get_xdata(), rows['time'])\n"
        "    np.testing.assert_array_equal(marker.get_ydata(), rows['flux'])\n"
        "for index in (0, 1):\n"
        "    path = results[(results['path_id'] == index) & (results['n_removed'] > 0)]\n"
        "    marker = axes[1].containers[index].lines[0]\n"
        "    np.testing.assert_array_equal(marker.get_xdata(), path['n_remaining'])\n"
        "    np.testing.assert_array_equal(marker.get_ydata(), path['delay_median_days'])\n"
        "    np.testing.assert_array_equal(axes[2].collections[index].get_offsets()[:, 1], path['posterior_ess'])\n"
    ))
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(notebook, km=manager, timeout=300,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    warnings_text = ''.join(output.text for cell in notebook.cells if cell.cell_type == 'code'
                            for output in cell.outputs if output.output_type == 'stream')
    assert 'stopped short' in warnings_text
    images = [output.data['image/png'] for cell in notebook.cells if cell.cell_type == 'code'
              for output in cell.outputs if output.output_type == 'display_data' and 'image/png' in output.data]
    assert len(images) == 1
    with Image.open(BytesIO(base64.b64decode(images[0]))) as figure:
        assert figure.width > 1000 and figure.height > 500
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


@pytest.mark.parametrize('truth_delay', [np.nan, np.inf, -np.inf, 1 + 1j, True,
                                         np.array([1.]), np.ma.array(1., mask=True)])
def test_gaussn_invalid_truth_fails_before_any_fit(monkeypatch, truth_delay):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType
    from unittest.mock import Mock
    from astropy.table import Table

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_truth_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    table = Table({'time': np.arange(8.), 'flux': np.arange(8.) + 1,
                   'fluxerr': np.ones(8), 'band': ['g'] * 8,
                   'image': ['A'] * 4 + ['B'] * 4})
    fit = Mock()
    config = module.DegradationConfig(delay_index=2)
    with pytest.raises(ValueError, match='truth delay must be'):
        module.run_degradation_experiment({'a': table, 'b': table}, {'a': 1., 'b': truth_delay}, fit, config)
    fit.assert_not_called()
    samples = np.zeros((3, 3))
    sampler = SimpleNamespace(results=SimpleNamespace(samples=samples, importance_weights=lambda: [1., 1., 1.]))
    with pytest.raises(ValueError, match='truth delay must be'):
        module.summarize_delay_posterior(sampler, truth_delay, config)


@pytest.mark.parametrize('index', [True, np.bool_(False), -1, 0.5, '2'])
def test_gaussn_invalid_delay_index_fails_before_any_fit(monkeypatch, index):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType
    from unittest.mock import Mock
    from astropy.table import Table

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_invalid_index_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    table = Table({'time': np.arange(8.), 'flux': np.arange(8.) + 1,
                   'fluxerr': np.ones(8), 'band': ['g'] * 8,
                   'image': ['A'] * 4 + ['B'] * 4})
    original = table.copy(copy_data=True)
    fit = Mock()
    with pytest.raises(ValueError, match='delay_index must identify'):
        module.run_degradation_experiment({'object': table}, {'object': 10.}, fit,
                                          module.DegradationConfig(delay_index=index))
    fit.assert_not_called()
    assert table.colnames == original.colnames
    for column in table.colnames:
        np.testing.assert_array_equal(table[column], original[column])


@pytest.mark.parametrize('importance_method', [False, True])
@pytest.mark.parametrize('readonly', [False, True])
def test_gaussn_posterior_summary_reuses_normalized_weight_sample_size(monkeypatch, importance_method, readonly):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType
    from unittest.mock import Mock
    from tdpy.statistics import effective_weight_sample_size, sum_of_products, weighted_squared_deviation_sum
    from tdpy.verbosity import print

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    print(f'Reading from {source}...')
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    assert module.effective_weight_sample_size is effective_weight_sample_size
    shared = Mock(wraps=effective_weight_sample_size)
    monkeypatch.setattr(module, 'effective_weight_sample_size', shared)
    assert module.weighted_squared_deviation_sum is weighted_squared_deviation_sum
    variance = Mock(wraps=weighted_squared_deviation_sum)
    monkeypatch.setattr(module, 'weighted_squared_deviation_sum', variance)
    assert module.sum_of_products is sum_of_products
    product = Mock(wraps=sum_of_products)
    monkeypatch.setattr(module, 'sum_of_products', product)
    raw_weights = np.array([1., 3., 6.])
    original_weights = raw_weights.copy()
    if readonly:
        raw_weights.setflags(write=False)
    samples = np.zeros((3, 3))
    samples[:, 2] = [8., 10., 14.]
    results = SimpleNamespace(samples=samples, logwt=np.log(raw_weights), logz=np.array([0.]))
    if importance_method:
        results.importance_weights = lambda: raw_weights

    summary = module.summarize_delay_posterior(SimpleNamespace(results=results), 10., module.DegradationConfig(delay_index=2))

    np.testing.assert_array_equal(raw_weights, original_weights)
    weights = raw_weights.copy() if importance_method else np.exp(results.logwt - results.logz[-1])
    weights /= np.sum(weights)
    assert summary['posterior_ess'] == float(1.0 / np.sum(weights**2))
    mean = np.sum(weights * samples[:, 2])
    assert summary['delay_mean_days'] == float(mean)
    assert summary['posterior_std_days'] == float(np.sqrt(np.sum(weights * (samples[:, 2] - mean)**2)))
    product.assert_called_once()
    np.testing.assert_array_equal(product.call_args.args[0], weights)
    np.testing.assert_array_equal(product.call_args.args[1], samples[:, 2])
    assert product.call_args.kwargs == {}
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], weights)
    assert shared.call_args.kwargs == {'normalized': True}
    variance.assert_called_once()
    np.testing.assert_array_equal(variance.call_args.args[0], samples[:, 2])
    np.testing.assert_array_equal(variance.call_args.args[1], weights)
    assert variance.call_args.args[2] == mean and variance.call_args.kwargs == {}


@pytest.mark.parametrize('truth_delay', [0., -1., np.float32(2.), np.array(3.), np.ma.array(4., mask=False)])
def test_gaussn_accepts_valid_truth_delay_scalars(monkeypatch, truth_delay):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_valid_truth_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    samples = np.zeros((3, 3))
    samples[:, 2] = [8., 10., 14.]
    sampler = SimpleNamespace(results=SimpleNamespace(samples=samples, importance_weights=lambda: [1., 3., 6.]))
    summary = module.summarize_delay_posterior(sampler, truth_delay, module.DegradationConfig(delay_index=2))
    assert summary['truth_delay_days'] == float(truth_delay)
    if float(truth_delay) == 0.:
        assert np.isnan(summary['fractional_error'])


@pytest.mark.parametrize('weights', [
    [-1., 2., 2.], [0., 0., 0.], [1., np.nan, 1.], [1., np.inf, 1.],
    [1., 1.], [[1., 1., 1.]],
])
def test_gaussn_posterior_summary_rejects_invalid_weights(monkeypatch, weights):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_weights_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    samples = np.zeros((3, 3))
    samples[:, 2] = [8., 10., 14.]
    results = SimpleNamespace(samples=samples, importance_weights=lambda: weights)
    with pytest.raises(ValueError, match='posterior weights'):
        module.summarize_delay_posterior(SimpleNamespace(results=results), 10., module.DegradationConfig(delay_index=2))


@pytest.mark.parametrize('offset', [-1000., 1000.])
def test_gaussn_posterior_summary_handles_extreme_log_weight_offsets(monkeypatch, offset):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_logweight_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    samples = np.zeros((3, 3))
    samples[:, 2] = [8., 10., 14.]
    log_weights = np.array([0., -1., -2.]) + offset
    original = log_weights.copy()
    results = SimpleNamespace(samples=samples, logwt=log_weights, logz=np.array([0.]))
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        summary = module.summarize_delay_posterior(SimpleNamespace(results=results), 10., module.DegradationConfig(delay_index=2))
    expected = np.exp([0., -1., -2.])
    expected /= expected.sum()
    assert summary['delay_mean_days'] == pytest.approx(np.dot(expected, samples[:, 2]))
    assert summary['posterior_ess'] == pytest.approx(1. / np.sum(expected**2))
    np.testing.assert_array_equal(log_weights, original)


@pytest.mark.parametrize('log_weights, log_evidence, valid', [
    ([0., -1., -np.inf], 0., True),
    ([-np.inf, -np.inf, -np.inf], 0., False),
    ([0., np.nan, -1.], 0., False),
    ([0., np.inf, -1.], 0., False),
    ([0., -1., -2.], np.inf, False),
])
def test_gaussn_posterior_summary_checks_log_weights(monkeypatch, log_weights, log_evidence, valid):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_logweight_validity_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    samples = np.zeros((3, 3))
    samples[:, 2] = [8., 10., 14.]
    results = SimpleNamespace(samples=samples, logwt=np.array(log_weights), logz=np.array([log_evidence]))
    if valid:
        summary = module.summarize_delay_posterior(SimpleNamespace(results=results), 10., module.DegradationConfig(delay_index=2))
        assert summary['delay_mean_days'] == pytest.approx((8. + 10. * np.exp(-1.)) / (1. + np.exp(-1.)))
    else:
        with pytest.raises(ValueError, match='posterior log weights and evidence must be valid'):
            module.summarize_delay_posterior(SimpleNamespace(results=results), 10., module.DegradationConfig(delay_index=2))


@pytest.mark.parametrize('weights, expected', [
    ([1., 0., 0.], 8.), ([0., 1., 0.], 10.), ([0., 0., 1.], 14.),
])
def test_gaussn_posterior_single_weight_has_no_false_constraint(monkeypatch, weights, expected):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_single_weight_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    samples = np.zeros((3, 3))
    samples[:, 2] = [8., 10., 14.]
    original = samples.copy()
    results = SimpleNamespace(samples=samples, importance_weights=lambda: weights)
    with np.errstate(divide='raise', invalid='raise'):
        summary = module.summarize_delay_posterior(SimpleNamespace(results=results), 10., module.DegradationConfig(delay_index=2))
    for key in ('q025_days', 'q16_days', 'delay_median_days', 'q84_days', 'q975_days'):
        assert summary[key] == expected
    assert summary['delay_mean_days'] == expected
    assert summary['posterior_ess'] == 1.
    assert not summary['constrained']
    np.testing.assert_array_equal(samples, original)


def test_gaussn_posterior_zero_weight_draws_do_not_change_quantiles(monkeypatch):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_zero_weight_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    samples = np.zeros((4, 3))
    samples[:, 2] = [1., 8., 14., 40.]
    results = SimpleNamespace(samples=samples, importance_weights=lambda: [0., 1., 1., 0.])
    summary = module.summarize_delay_posterior(SimpleNamespace(results=results), 10., module.DegradationConfig(delay_index=2))
    expected = module.dyfunc.quantile([8., 14.], [.025, .16, .5, .84, .975], weights=[.5, .5])
    actual = [summary[key] for key in ('q025_days', 'q16_days', 'delay_median_days', 'q84_days', 'q975_days')]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('invalid_delay', [np.nan, np.inf, -np.inf])
def test_gaussn_nonfinite_delay_reports_failed_fit(monkeypatch, invalid_delay):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType
    from astropy.table import Table

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_nonfinite_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    samples = np.zeros((3, 3))
    samples[:, 2] = [8., 10., invalid_delay]
    original = samples.copy()
    sampler = SimpleNamespace(results=SimpleNamespace(samples=samples, importance_weights=lambda: [0.3, 0.6, 0.1]))
    table = Table({'time': np.arange(8.), 'flux': np.arange(8.) + 1,
                   'fluxerr': np.ones(8), 'band': ['g'] * 8,
                   'image': ['A'] * 4 + ['B'] * 4})
    config = module.DegradationConfig(delay_index=2, n_paths=1, max_removed_groups=0)
    with pytest.raises(ValueError, match='posterior delay samples must be finite'):
        module.summarize_delay_posterior(sampler, 10., config)
    records = module.run_degradation_experiment({'object': table}, {'object': 10.},
                                                lambda table, seed: sampler, config)
    assert len(records) == 1 and not records.iloc[0]['fit_success']
    assert 'posterior delay samples must be finite' in records.iloc[0]['failure_reason']
    np.testing.assert_array_equal(samples, original)


@pytest.mark.parametrize('field', ['samples', 'weights', 'logwt', 'logz'])
@pytest.mark.parametrize('kind', ['masked', 'complex', 'unmasked'])
def test_gaussn_posterior_summary_preserves_input_masks(monkeypatch, field, kind):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_posterior_mask_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    samples = np.zeros((3, 3))
    samples[:, 2] = [8., 10., 14.]
    values = {'samples': samples, 'weights': np.array([1., 3., 6.]),
              'logwt': np.log([1., 3., 6.]), 'logz': np.array([0.])}
    if kind == 'complex':
        values[field] = values[field].astype(complex)
    else:
        values[field] = np.ma.array(values[field], mask=np.zeros(values[field].shape, dtype=bool))
        if kind == 'masked':
            values[field].mask.flat[-1] = True
    results = SimpleNamespace(samples=values['samples'], logwt=values['logwt'], logz=values['logz'])
    if field in ('samples', 'weights'):
        results.importance_weights = lambda: values['weights']
    if kind == 'unmasked':
        summary = module.summarize_delay_posterior(SimpleNamespace(results=results), 10., module.DegradationConfig(delay_index=2))
        assert summary['delay_mean_days'] == pytest.approx(12.2)
    else:
        with pytest.raises(ValueError, match='unmasked real values'):
            module.summarize_delay_posterior(SimpleNamespace(results=results), 10., module.DegradationConfig(delay_index=2))
        if kind == 'masked':
            assert np.ma.is_masked(values[field])


def test_gaussn_posterior_summary_normalizes_large_finite_weights(monkeypatch):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_large_weights_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    samples = np.zeros((3, 3))
    samples[:, 2] = [8., 10., 14.]
    weights = np.full(3, 1.e308)
    results = SimpleNamespace(samples=samples, importance_weights=lambda: weights)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        summary = module.summarize_delay_posterior(SimpleNamespace(results=results), 10., module.DegradationConfig(delay_index=2))
    assert summary['delay_mean_days'] == pytest.approx((8. + 10. + 14.) / 3.)
    assert summary['posterior_ess'] == pytest.approx(3.)
    np.testing.assert_array_equal(weights, np.full(3, 1.e308))


@pytest.mark.parametrize('column', ['time', 'flux', 'fluxerr', 'band', 'image'])
@pytest.mark.parametrize('masked', [False, True])
def test_gaussn_structural_status_preserves_missing_data(monkeypatch, column, masked):
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType
    from unittest.mock import Mock
    from astropy.table import MaskedColumn, Table

    pytest.importorskip('dynesty')
    gaussn = ModuleType('gaussn')
    gaussn.utils = SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'gaussn', gaussn)
    source = Path(__file__).parents[1] / 'src' / 'rubinscssl' / 'gaussn_utils.py'
    specification = importlib.util.spec_from_file_location('rubinscssl_gaussn_mask_test', source)
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, module)
    specification.loader.exec_module(module)
    table = Table({'time': np.arange(8.), 'flux': np.arange(8.) + 1,
                   'fluxerr': np.ones(8), 'band': ['g'] * 8,
                   'image': ['A'] * 4 + ['B'] * 4})
    mask = np.zeros(8, dtype=bool)
    mask[0] = masked
    table.replace_column(column, MaskedColumn(table[column], mask=mask))
    original = table.copy(copy_data=True)
    eligible, reason, _ = module.structural_status(table, module.DegradationConfig())
    assert eligible is not masked
    assert reason == ('masked_values' if masked else 'ok')
    np.testing.assert_array_equal(table[column].mask, original[column].mask)
    if masked:
        fit = Mock()
        results = module.run_degradation_experiment({'object': table}, {'object': 1.}, fit,
                                                    module.DegradationConfig(delay_index=2))
        assert results.iloc[0]['failure_reason'] == 'masked_values'
        fit.assert_not_called()


def test_make_matched_curve_pair_preserves_factory_calls_and_objects():
    from unittest.mock import Mock, call

    times = np.array([1., 2.])
    model = np.array([10., 11.])
    observed = np.array([10.5, 11.5])
    errors = np.array([0.1, 0.2])
    ideal_curve, observed_curve = object(), object()
    factory = Mock(side_effect=[ideal_curve, observed_curve])
    actual = make_matched_curve_pair(times, model, observed, errors, factory=factory,
                                     telescope_name='Test', ideal_name='A_model_ideal', observed_name='A')
    assert actual == (ideal_curve, observed_curve)
    assert factory.call_args_list == [
        call(times, model, errors, telescopename='Test', object='A_model_ideal', verbose=False),
        call(times, observed, errors, telescopename='Test', object='A', verbose=False),
    ]


@pytest.mark.parametrize('failed_call', [1, 2])
def test_make_matched_curve_pair_propagates_factory_failures(failed_call):
    from unittest.mock import Mock

    error = RuntimeError('factory failed')
    factory = Mock(side_effect=[error] if failed_call == 1 else [object(), error])
    values = np.array([1., 2.])
    with pytest.raises(RuntimeError) as caught:
        make_matched_curve_pair(values, values, values, values, factory=factory,
                                telescope_name='Test', ideal_name='A_model_ideal', observed_name='A')
    assert caught.value is error
    assert factory.call_count == failed_call


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('include_mean', [False, True])
@pytest.mark.parametrize('time_values', [[], [9.], [1., 1., 1.], [0., 2., 8., 9.], [0., np.nan, 2.]])
def test_filtered_curve_summary_reuses_cadence_and_gaps(dtype, include_mean, time_values, monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.curve_features as features
    from tdpy.statistics import median_spacing

    times = np.array(time_values, dtype=dtype)
    magnitudes = np.arange(times.size, dtype=dtype) + dtype(10.)
    errors = np.arange(times.size, dtype=dtype) + dtype(1.)
    originals = [values.copy() for values in (times, magnitudes, errors)]
    if times.size:
        gaps = np.diff(times)
        expected = {'n': len(times), 'baseline': float(times[-1] - times[0]) if times.size > 1 else 0.,
                    'median_cadence': float(np.median(gaps)) if gaps.size else np.nan,
                    'max_gap': float(np.max(gaps)) if gaps.size else np.nan,
                    'median_error': float(np.median(errors)), 'median_magnitude': float(np.median(magnitudes))}
        if include_mean:
            expected['mean_error'] = float(np.mean(errors))
    else:
        expected = {'n': 0, 'baseline': np.nan, 'median_cadence': np.nan, 'max_gap': np.nan,
                    'median_error': np.nan, 'median_magnitude': np.nan}
        if include_mean:
            expected['mean_error'] = np.nan
    assert features.median_spacing is median_spacing
    shared = Mock(wraps=median_spacing)
    monkeypatch.setattr(features, 'median_spacing', shared)
    actual = features._summarize_filtered_curve(times, magnitudes, errors, include_mean=include_mean)
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_equal(actual[key], expected[key])
        assert type(actual[key]) is type(expected[key])
    assert shared.call_count == int(times.size > 1)
    if times.size > 1:
        assert shared.call_args.args[0] is times
        assert shared.call_args.kwargs == {'return_differences': True}
    for values, original in zip((times, magnitudes, errors), originals):
        np.testing.assert_equal(values, original)


@pytest.mark.parametrize('dtype', [np.int16, np.float32, np.float64])
@pytest.mark.parametrize('as_list', [False, True])
def test_prepare_matched_curve_inputs_preserves_conversion_and_values(dtype, as_list):
    arrays = [np.array([3, 1, 2], dtype=dtype)] + [np.arange(6, dtype=dtype).reshape(3, 2) for _ in range(3)]
    originals = [values.copy() for values in arrays]
    inputs = [values.tolist() for values in arrays] if as_list else arrays
    result = prepare_matched_curve_inputs(*inputs)
    for values, original in zip(result, originals, strict=True):
        np.testing.assert_array_equal(values, original.astype(float))
        assert values.dtype == np.dtype(float)
    for values, original in zip(arrays, originals, strict=True):
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize('invalid_index', [1, 2, 3])
def test_prepare_matched_curve_inputs_preserves_shape_errors(invalid_index):
    values = [np.arange(3.), np.ones((3, 2)), np.ones((3, 2)), np.ones((3, 2))]
    names = ('times', 'model_magnitudes', 'observed_magnitudes', 'magnitude_errors')
    values[invalid_index] = np.ones((3, 1))
    with pytest.raises(ValueError, match=rf'{names[invalid_index]} has shape \(3, 1\); expected \(3, 2\)'):
        prepare_matched_curve_inputs(*values)


def test_prepare_matched_curve_inputs_converts_all_arrays_before_shape_checks():
    with pytest.raises(ValueError, match='could not convert string to float'):
        prepare_matched_curve_inputs(np.arange(3.), np.ones((3, 1)), np.ones((3, 2)), [['invalid']])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('empty', [False, True])
@pytest.mark.parametrize('masked_index', [None, 0, 1, 2, 3])
def test_matched_curve_samples_preserve_joint_mask_and_time_order(dtype, empty, masked_index, monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.curve_features as features
    from tdpy.statistics import finite_pair_mask

    times = np.array([4., 1., 3., 2., np.nan, 5., 6.], dtype=dtype)
    model = np.array([10., 11., 12., 13., 14., np.nan, 16.], dtype=dtype)
    observed = np.array([20., 21., np.inf, 23., 24., 25., 26.], dtype=dtype)
    errors = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.], dtype=dtype)
    arrays = [times, model, observed, errors]
    if masked_index is not None:
        arrays[masked_index] = np.ma.array(arrays[masked_index], mask=[False, True, False, False, False, False, False])
    if empty:
        arrays = [values[:0] for values in arrays]
    original = [values.copy() for values in arrays]
    valid = np.isfinite(arrays[0]) & np.isfinite(arrays[1]) & np.isfinite(arrays[2]) & np.isfinite(arrays[3]) & (arrays[3] > 0.)
    order = np.argsort(arrays[0][valid])
    assert features.finite_pair_mask is finite_pair_mask
    shared = Mock(wraps=finite_pair_mask)
    monkeypatch.setattr(features, 'finite_pair_mask', shared)
    actual = matched_curve_samples(*arrays)
    for values, expected, before in zip(actual, arrays, original, strict=True):
        np.testing.assert_array_equal(values, expected[valid][order])
        np.testing.assert_array_equal(np.ma.getmaskarray(values), np.ma.getmaskarray(expected[valid][order]))
        assert values.dtype == dtype
        np.testing.assert_array_equal(expected, before)
    assert shared.call_count == 2
    assert shared.call_args_list[0].args[0] is arrays[0] and shared.call_args_list[0].args[1] is arrays[1]
    assert shared.call_args_list[1].args[0] is arrays[2] and shared.call_args_list[1].args[1] is arrays[3]


@pytest.mark.parametrize('parallel', [False, True])
@pytest.mark.parametrize('count', [0, 1, 3])
def test_matched_curve_diagnostics_preserves_constructor_conventions(parallel, count):
    from unittest.mock import Mock
    from rubinscssl.curve_features import curve_sampling_diagnostics, matched_curve_diagnostics

    times = np.array([1., 2., 3., 4.])
    valid_times = times[:count]
    errors = np.array([0.1, 0.2, 0.4])[:count]
    originals = [values.copy() for values in (times, valid_times, errors)]
    baseline, cadence = curve_sampling_diagnostics(valid_times)
    expected = {'n_valid_A': count, 'n_removed_A': len(times) - count}
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter('always')
        if parallel:
            expected['median_error_A'] = float(np.median(errors))
        expected['baseline_A'] = float(baseline) if parallel and count >= 2 else baseline
        expected['median_cadence_A'] = float(cadence) if parallel and count >= 2 else cadence
        if not parallel:
            expected['median_error_A'] = np.median(errors) if count else np.nan
    sampling = Mock(wraps=curve_sampling_diagnostics)
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter('always')
        actual = matched_curve_diagnostics(times, valid_times, errors, 'A', parallel=parallel,
                                           sampling_diagnostics=sampling)
    assert list(actual) == list(expected)
    for key in expected:
        np.testing.assert_equal(actual[key], expected[key])
        assert type(actual[key]) is type(expected[key])
    assert [(item.category, str(item.message)) for item in actual_warnings] == [
        (item.category, str(item.message)) for item in expected_warnings
    ]
    assert sampling.call_count == 1 and sampling.call_args.args[0] is valid_times
    for values, original in zip((times, valid_times, errors), originals, strict=True):
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
def test_curve_constructors_preserve_matched_epochs_and_labels(module_name, monkeypatch):
    from unittest.mock import Mock

    module = importlib.import_module(f'rubinscssl.{module_name}')
    from rubinscssl.curve_features import curve_sampling_diagnostics, matched_curve_diagnostics

    assert module.curve_sampling_diagnostics is curve_sampling_diagnostics
    assert module.matched_curve_diagnostics is matched_curve_diagnostics
    cadence = Mock(wraps=curve_sampling_diagnostics)
    monkeypatch.setattr(module, 'curve_sampling_diagnostics', cadence)
    diagnostics_helper = Mock(wraps=matched_curve_diagnostics)
    monkeypatch.setattr(module, 'matched_curve_diagnostics', diagnostics_helper)
    shared = Mock(wraps=module.matched_curve_samples)
    prepare = Mock(wraps=module.prepare_matched_curve_inputs)
    make_pair = Mock(wraps=module.make_matched_curve_pair)
    monkeypatch.setattr(module, 'matched_curve_samples', shared)
    monkeypatch.setattr(module, 'prepare_matched_curve_inputs', prepare)
    monkeypatch.setattr(module, 'make_matched_curve_pair', make_pair)
    times = np.array([4., 1., 3., 2., 5.])
    model = np.array([[10., 20.], [11., 21.], [12., 22.], [13., 23.], [14., 24.]])
    observed = model + 0.5
    observed[2, 0] = np.nan
    errors = np.full_like(model, 0.1)
    errors[0, 1] = 0.
    originals = [values.copy() for values in (times, model, observed, errors)]

    result = module.make_pycs3_curve_sets(times, model, observed, errors, telescope_name='Test')

    prepare.assert_called_once_with(times, model, observed, errors)
    assert shared.call_count == 2
    assert make_pair.call_count == 2
    assert cadence.call_count == 2
    assert diagnostics_helper.call_count == 2
    for index, name in enumerate(('A', 'B')):
        valid = np.isfinite(observed[:, index]) & (errors[:, index] > 0.)
        order = np.argsort(times[valid])
        ideal, actual = result['ideal_model_lcs'][index], result['observed_lcs'][index]
        np.testing.assert_array_equal(ideal.jds, times[valid][order])
        np.testing.assert_array_equal(actual.jds, times[valid][order])
        np.testing.assert_array_equal(ideal.mags, model[valid, index][order])
        np.testing.assert_array_equal(actual.mags, observed[valid, index][order])
        np.testing.assert_array_equal(actual.magerrs, errors[valid, index][order])
        assert actual.object == name
        assert ideal.object == (name if module_name.endswith('parallel') else f'{name}_model_ideal')
        assert result['diagnostics'][f'n_valid_{name}'] == valid.sum()
        assert result['diagnostics'][f'n_removed_{name}'] == (~valid).sum()
        sorted_times = times[valid][order]
        np.testing.assert_array_equal(cadence.call_args_list[index].args[0], sorted_times)
        diagnostics = result['diagnostics']
        assert diagnostics[f'baseline_{name}'] == sorted_times[-1] - sorted_times[0]
        assert diagnostics[f'median_cadence_{name}'] == np.median(np.diff(sorted_times))
        assert diagnostics[f'median_error_{name}'] == np.median(errors[valid, index][order])
    for values, original in zip((times, model, observed, errors), originals, strict=True):
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize('masked_index', [0, 1, 2, 3])
def test_curve_constructors_reject_masked_inputs_without_modification(module_name, masked_index):
    module = importlib.import_module(f'rubinscssl.{module_name}')
    values = [np.arange(4.), np.ones((4, 2)), np.ones((4, 2)), np.full((4, 2), 0.1)]
    values[masked_index] = np.ma.array(values[masked_index], mask=False)
    values[masked_index].mask.flat[0] = True
    original = values[masked_index].copy()

    with pytest.raises(ValueError, match='must not contain masked values'):
        module.make_pycs3_curve_sets(*values)

    np.testing.assert_array_equal(values[masked_index].data, original.data)
    np.testing.assert_array_equal(values[masked_index].mask, original.mask)


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
def test_curve_constructors_accept_fully_unmasked_inputs(module_name):
    module = importlib.import_module(f'rubinscssl.{module_name}')
    values = [np.ma.array(np.arange(4.), mask=False), np.ma.array(np.ones((4, 2)), mask=False),
              np.ma.array(np.ones((4, 2)), mask=False), np.ma.array(np.full((4, 2), 0.1), mask=False)]
    result = module.make_pycs3_curve_sets(*values)
    assert result['diagnostics']['n_valid_A'] == result['diagnostics']['n_valid_B'] == 4
    assert all(not np.ma.is_masked(value) for value in values)


def test_synthetic_pycs3_notebook_runs_in_fresh_kernel(tmp_path):
    import base64
    from io import BytesIO
    from pathlib import Path
    import sys
    from PIL import Image
    from tdpy.verbosity import print

    pytest.importorskip('pycs3')
    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec

    path = Path(__file__).parents[1] / 'examples' / 'synthetic_pycs3_delay.ipynb'
    print(f'Reading from {path}...')
    original = path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    assert all(cell.metadata['id'] == cell.id and cell.metadata['language']
               for cell in notebook.cells)
    assert all(not cell.get('outputs') for cell in notebook.cells)
    notebook.cells.append(nbformat.v4.new_code_cell(
        "assert fit['status'] == 'success'\n"
        "assert abs(fit['delay'] + injected_delay) < 1.0\n"
        "assert len(curves['observed_lcs'][0].jds) == len(times) == 100\n"
    ))
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(notebook, km=manager, timeout=120,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    images = [output.data['image/png'] for cell in notebook.cells if cell.cell_type == 'code'
              for output in cell.outputs if output.output_type == 'display_data' and 'image/png' in output.data]
    assert len(images) == 1
    with Image.open(BytesIO(base64.b64decode(images[0]))) as figure:
        assert figure.width > 1000 and figure.height > 500
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


def test_parallel_curve_constructor_retains_minimum_points():
    from rubinscssl.pycs3_utils_multistart_parallel import make_pycs3_curve_sets

    times = np.array([1., 2.])
    values = np.ones((2, 2))
    errors = np.array([[0.1, 0.1], [0., 0.1]])
    with pytest.raises(ValueError, match='Image A has only 1 valid points'):
        make_pycs3_curve_sets(times, values, values, errors)


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize('count', [0, 1, 3])
def test_curve_constructors_preserve_sparse_timing_diagnostics(module_name, count, monkeypatch):
    module = importlib.import_module(f'rubinscssl.{module_name}')
    monkeypatch.setattr(module, 'make_matched_curve_pair', lambda *args, **kwargs: (object(), object()))
    monkeypatch.setattr(module.pycs3.gen.mrg, 'colourise', lambda curves: None)
    times = np.array([3., 1., 2.])[:count]
    values = np.ones((count, 2))
    errors = np.full((count, 2), 0.1)
    options = {'minimum_points': 0} if module_name.endswith('parallel') else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = module.make_pycs3_curve_sets(times, values, values, errors, **options)
    diagnostics = result['diagnostics']
    for name in ('A', 'B'):
        baseline = (np.sort(times)[-1] - np.sort(times)[0]) if count >= 2 else np.nan
        cadence = np.median(np.diff(np.sort(times))) if count >= 2 else np.nan
        np.testing.assert_equal(diagnostics[f'baseline_{name}'], baseline)
        np.testing.assert_equal(diagnostics[f'median_cadence_{name}'], cadence)
        assert diagnostics[f'n_valid_{name}'] == count
        assert diagnostics[f'n_removed_{name}'] == 0
        if count >= 2:
            expected_type = float if module_name.endswith('parallel') else np.float64
            assert type(diagnostics[f'baseline_{name}']) is expected_type
            assert type(diagnostics[f'median_cadence_{name}']) is expected_type
        np.testing.assert_equal(diagnostics[f'median_error_{name}'], 0.1 if count else np.nan)
    assert bool(caught) == (count == 0 and module_name.endswith('parallel'))


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize('invalid_index', [1, 2, 3])
def test_curve_constructors_preserve_shape_validation(module_name, invalid_index):
    module = importlib.import_module(f'rubinscssl.{module_name}')
    values = [np.arange(3.), np.ones((3, 2)), np.ones((3, 2)), np.ones((3, 2))]
    names = ('times', 'model_magnitudes', 'observed_magnitudes', 'magnitude_errors')
    values[invalid_index] = np.ones((3, 1))
    with pytest.raises(ValueError, match=names[invalid_index]):
        module.make_pycs3_curve_sets(*values)


@pytest.mark.parametrize(('measured_count', 'true_count'), [(0, 0), (1, 3), (3, 1), (4, 4)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mock_pairwise_delays_preserve_alignment_and_finite_mask(measured_count, true_count, dtype, monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.curve_features as features
    from tdpy.statistics import finite_values_mask

    measured = np.array([[0., 1.], [2., np.nan], [np.inf, 3.], [5., 8.]], dtype=dtype)[:measured_count]
    truth = np.array([[0.5, 2.], [1., 3.], [np.inf, np.inf], [4., 7.]], dtype=dtype)[:true_count]
    original = [measured.copy(), truth.copy()]
    count = min(measured_count, true_count)
    assert features.finite_values_mask is finite_values_mask
    shared = Mock(wraps=finite_values_mask)
    monkeypatch.setattr(features, 'finite_values_mask', shared)
    with np.errstate(invalid='ignore'):
        measured_delay = measured[:count, 1] - measured[:count, 0]
        true_delay = truth[:count, 1] - truth[:count, 0]
        errors = measured_delay - true_delay
        finite = np.isfinite(measured_delay) & np.isfinite(true_delay) & np.isfinite(errors)
        actual = mock_pairwise_delays(measured, truth)
    for value, expected in zip(actual, (measured_delay, true_delay, errors, finite), strict=True):
        np.testing.assert_array_equal(value, expected)
        assert value.dtype == expected.dtype
    assert shared.call_args.args[0] is actual[0] and shared.call_args.args[1] is actual[1]
    assert shared.call_args.args[2] is actual[2]
    shared.assert_called_once()
    np.testing.assert_array_equal(measured, original[0])
    np.testing.assert_array_equal(truth, original[1])


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
def test_mock_initial_result_preserves_schema_on_validation_failure(module_name, tmp_path, monkeypatch):
    from unittest.mock import Mock
    from rubinscssl.curve_features import initial_mock_result

    module = importlib.import_module(f'rubinscssl.{module_name}')
    monkeypatch.setattr(module, 'perf_counter', lambda: 10.)
    assert module.initial_mock_result is initial_mock_result
    shared = Mock(wraps=initial_mock_result)
    monkeypatch.setattr(module, 'initial_mock_result', shared)
    optimizer = Mock()
    destination = tmp_path / 'not_created'
    kwargs = {'nworkers': '3'} if module_name.endswith('parallel') else {}
    result = module.run_pycs3_mocks(
        [], generative_optimizer=optimizer, generative_optimizer_kwargs=None,
        measurement_optimizer=optimizer, measurement_optimizer_kwargs=None,
        estimator_name='test', destpath=destination, simset='sim', optset='opt', n=2, npkl=3,
        catastrophic_threshold_days=None, catastrophic_threshold_percentage=.1, **kwargs,
    )
    keys = ['estimator', 'simset', 'optset', 'status', 'mockable', 'calibrated', 'failure_stage',
            'n_requested', 'n_returned', 'n_finite', 'n_failed_or_missing', 'failure_fraction',
            'median_bias', 'mean_bias', 'random_error', 'total_error', 'rmse', 'error_p16', 'error_p50',
            'error_p84', 'measured_delay_p16', 'measured_delay_p50', 'measured_delay_p84',
            'true_delay_p16', 'true_delay_p50', 'true_delay_p84', 'catastrophic_threshold_days',
            'catastrophic_threshold_percentage', 'catastrophic_fraction', 'n_valid_A', 'n_valid_B',
            'fitted_timeshift_A', 'fitted_timeshift_B', 'fitted_delay']
    if module_name.endswith('parallel'):
        keys += ['nworkers_requested', 'nworkers_used']
        assert result['nworkers_requested'] == 3 and result['nworkers_used'] == 0
    keys += ['warning_count', 'warnings', 'exception_type', 'exception_message', 'traceback',
             'simulation_directory', 'result_directory', 'runtime_seconds']
    assert list(result) == keys
    assert result['status'] == 'validation_failed' and result['failure_stage'] == 'validation'
    assert result['n_requested'] == result['n_failed_or_missing'] == 6
    assert result['n_returned'] == result['n_finite'] == 0 and result['failure_fraction'] == 1.
    assert result['catastrophic_threshold_days'] is None and result['catastrophic_threshold_percentage'] == .1
    assert result['warning_count'] == 0 and result['warnings'] == [] and result['runtime_seconds'] == 0.
    assert result['simulation_directory'] == str(destination / 'sims_sim')
    assert result['result_directory'] == str(destination / 'sims_sim_opt_opt')
    assert not destination.exists()
    optimizer.assert_not_called()
    shared.assert_called_once_with('test', 'sim', 'opt', 6, None, .1,
                                   destination / 'sims_sim', destination / 'sims_sim_opt_opt', **kwargs)


def test_initial_mock_result_keeps_worker_policy_and_independent_warnings(tmp_path):
    from rubinscssl.curve_features import initial_mock_result

    args = ('test', 'sim', 'opt', 6, None, .1, tmp_path / 'simulation', tmp_path / 'result')
    first = initial_mock_result(*args)
    second = initial_mock_result(*args, nworkers='3')
    first['warnings'].append('first')
    assert second['warnings'] == []
    assert 'nworkers_requested' not in first and second['nworkers_requested'] == 3
    with pytest.raises(TypeError):
        initial_mock_result(*args, nworkers=None)


@pytest.mark.parametrize(('finite', 'returned', 'requested'), [
    ([], 0, 6), ([False, False], 2, 6), ([True, False, True], 3, 6),
    ([True, True, True], 3, 2), ([True, False], 7, 5),
])
def test_mock_result_counts_preserve_requested_denominator(finite, returned, requested):
    from rubinscssl.curve_features import mock_result_counts

    mask = np.array(finite, dtype=bool)
    original = mask.copy()
    count = int(np.sum(mask))
    failed = max(0, requested - count)
    expected = {'n_returned': int(returned), 'n_finite': count,
                'n_failed_or_missing': failed, 'failure_fraction': failed / requested}
    actual = mock_result_counts(mask, returned, requested)
    assert actual == expected and list(actual) == list(expected)
    assert [type(value) for value in actual.values()] == [type(value) for value in expected.values()]
    np.testing.assert_array_equal(mask, original)


def test_mock_result_counts_preserve_zero_denominator_error():
    from rubinscssl.curve_features import mock_result_counts

    with pytest.raises(ZeroDivisionError):
        mock_result_counts(np.array([], dtype=bool), 0, 0)


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
def test_mock_fitting_paths_reuse_paired_delay_assignment(module_name):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    from tdpy.verbosity import print

    module = importlib.import_module(f'rubinscssl.{module_name}')
    assert module.mock_pairwise_delays is mock_pairwise_delays
    source = Path(module.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                      and node.value.func.id == 'mock_pairwise_delays')
    measured = np.array([[0., 1.], [1., np.nan], [3., 6.]])
    truth = np.array([[1., 3.], [1., 2.]])
    shared = Mock(wraps=module.mock_pairwise_delays)
    namespace = {'mock_pairwise_delays': shared, 'measured_shifts': measured, 'true_shifts': truth}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    for name, expected in zip(('measured_delays', 'true_delays', 'delay_errors', 'finite'),
                              mock_pairwise_delays(measured, truth), strict=True):
        np.testing.assert_array_equal(namespace[name], expected)
    shared.assert_called_once_with(measured, truth)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [1, 5, 20])
def test_mock_delay_percentiles_retain_original_arrays_and_precision(dtype, size, monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.curve_features as curve_features
    from tdpy.statistics import percentile_triplet

    measured = np.linspace(-1., 2., size, dtype=dtype)
    truth = np.linspace(-2., 1., size, dtype=dtype)
    errors = measured - truth
    original = [values.copy() for values in (errors, measured, truth)]
    shared = Mock(wraps=percentile_triplet)
    monkeypatch.setattr(curve_features, 'percentile_triplet', shared)
    actual = mock_delay_percentiles(errors, measured, truth)
    for values, expected, before in zip(actual, (errors, measured, truth), original, strict=True):
        reference = np.percentile(expected, [16.0, 50.0, 84.0])
        np.testing.assert_array_equal(values, reference)
        assert values.dtype == reference.dtype
        np.testing.assert_array_equal(expected, before)
    assert shared.call_count == 3
    for call, values in zip(shared.call_args_list, (errors, measured, truth), strict=True):
        assert call.args[0] is values and not call.kwargs


@pytest.mark.parametrize('parallel', [False, True])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('thresholds', [(5., .1), (0., .1), (None, .1), (5., None)])
def test_mock_delay_summary_matches_original_formulas(parallel, dtype, thresholds):
    from rubinscssl.curve_features import mock_delay_summary

    errors = np.array([-1., .5, 5., 6.], dtype=dtype)
    truth = np.array([4., 3.5, 5., 5.], dtype=dtype)
    measured = truth + errors
    before = [array.copy() for array in (errors, measured, truth)]
    percentiles = [np.percentile(array, [16., 50., 84.]) for array in (errors, measured, truth)]
    random_error = float(.5 * (percentiles[0][2] - percentiles[0][0]))
    median_bias = float(percentiles[0][1])
    total = np.hypot(random_error, median_bias) if parallel else np.sqrt(random_error**2 + median_bias**2)
    expected_fraction = (np.nan if None in thresholds else
                         np.mean(np.abs(errors) > np.maximum(thresholds[0], thresholds[1] * np.abs(truth))))
    result = mock_delay_summary(errors, measured, truth, *thresholds, parallel=parallel)
    assert result['status'] == 'success' and result['calibrated'] is True
    assert result['median_bias'] == median_bias
    assert result['mean_bias'] == float(np.mean(errors))
    assert result['random_error'] == random_error
    assert result['total_error'] == float(total)
    assert result['rmse'] == float(np.sqrt(np.mean(errors**2)))
    for prefix, values in zip(('error', 'measured_delay', 'true_delay'), percentiles, strict=True):
        assert [result[f'{prefix}_p{number}'] for number in (16, 50, 84)] == list(values)
    np.testing.assert_equal(result['catastrophic_fraction'], expected_fraction)
    for array, original in zip((errors, measured, truth), before, strict=True):
        np.testing.assert_array_equal(array, original)


def test_mock_delay_summary_preserves_extreme_uncertainty_conventions():
    from rubinscssl.curve_features import mock_delay_summary

    errors = np.array([1e200])
    truth = np.array([0.])
    with np.errstate(over='ignore'):
        with pytest.raises(OverflowError):
            mock_delay_summary(errors, errors, truth, 5., .1)
        result = mock_delay_summary(errors, errors, truth, 5., .1, parallel=True)
    assert result['total_error'] == 1e200
    assert result['rmse'] == np.inf


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize('threshold_days', [0., 5., None])
@pytest.mark.parametrize('threshold_fraction', [0.1, None])
def test_mock_fitting_summary_retains_each_uncertainty_convention(module_name, threshold_days, threshold_fraction):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    from rubinscssl.curve_features import mock_delay_summary
    from tdpy.verbosity import print

    module = importlib.import_module(f'rubinscssl.{module_name}')
    assert module.mock_delay_summary is mock_delay_summary
    source = Path(module.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    statement = next(node for node in ast.walk(tree) if isinstance(node, ast.Expr)
                     and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                     and node.value.func.attr == 'update' and node.value.args
                     and isinstance(node.value.args[0], ast.Call)
                     and isinstance(node.value.args[0].func, ast.Name)
                     and node.value.args[0].func.id == 'mock_delay_summary')
    errors = np.array([-1., 0.5, 5., 6.])
    truth = np.array([4., 3.5, 5., 5.])
    measured = truth + errors
    result = {}
    shared = Mock(wraps=mock_delay_summary)
    namespace = {'mock_delay_summary': shared,
                 'finite_errors': errors, 'finite_measured': measured, 'finite_true': truth,
                 'result': result,
                 'catastrophic_threshold_days': threshold_days, 'catastrophic_threshold_percentage': threshold_fraction}
    exec(compile(ast.Module(body=[statement], type_ignores=[]), str(source), 'exec'), namespace)
    assert shared.call_args.args == (errors, measured, truth, threshold_days, threshold_fraction)
    assert shared.call_args.kwargs == ({'parallel': True} if module_name.endswith('parallel') else {})
    percentiles = np.percentile(errors, [16., 50., 84.])
    random_error = float(0.5 * (percentiles[2] - percentiles[0]))
    median_bias = float(percentiles[1])
    total = (np.hypot(random_error, median_bias) if module_name.endswith('parallel')
             else np.sqrt(random_error**2 + median_bias**2))
    assert result['status'] == 'success' and result['calibrated'] is True
    assert result['median_bias'] == median_bias
    assert result['random_error'] == random_error
    assert result['total_error'] == float(total)
    assert result['mean_bias'] == float(np.mean(errors))
    assert result['rmse'] == float(np.sqrt(np.mean(errors**2)))
    expected_catastrophic = (np.nan if threshold_days is None or threshold_fraction is None else
                             np.mean(np.abs(errors) > np.maximum(threshold_days, threshold_fraction * np.abs(truth))))
    np.testing.assert_equal(result['catastrophic_fraction'], expected_catastrophic)


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize(('thresholds', 'expected_fraction'), [
    ({}, .25),
    ({'catastrophic_threshold_days': 0., 'catastrophic_threshold_percentage': .1}, .5),
    ({'catastrophic_threshold_days': None}, np.nan),
    ({'catastrophic_threshold_percentage': None}, np.nan),
])
@pytest.mark.parametrize('all_invalid', [False, True])
@pytest.mark.parametrize(('measured_count', 'true_count'), [(6, 6), (6, 5), (5, 6)])
def test_native_mock_fit_reports_fraction_over_finite_pairs(module_name, thresholds, expected_fraction, all_invalid,
                                                       measured_count, true_count, tmp_path, monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock
    import rubinscssl.curve_features as curve_features
    from rubinscssl.curve_features import mock_result_counts

    module = importlib.import_module(f'rubinscssl.{module_name}')

    class Curve:
        def __init__(self, name):
            self.jds = np.array([0., 1., 2.])
            self.mags = np.array([20., 21., 22.])
            self.magerrs = np.array([.1, .2, .3])
            self.timeshift = 0.
            self.object = name

        def resetshifts(self):
            self.timeshift = 0.

    def apply_shifts(curves, *, timeshifts, magshifts):
        for curve, shift in zip(curves, timeshifts):
            curve.timeshift = shift

    def draw_mocks(curves, **kwargs):
        (Path(kwargs['destpath']) / f"sims_{kwargs['simset']}").mkdir()

    def optimize_serial(simset, curves, optimizer, **kwargs):
        (Path(kwargs['destpath']) / f"sims_{simset}_opt_{kwargs['optset']}").mkdir()

    def optimize_parallel(**kwargs):
        (Path(kwargs['destpath']) / f"sims_{kwargs['simset']}_opt_{kwargs['optset']}").mkdir()
        return []

    errors = np.array([5., 6., -1., 0., np.nan, np.inf])  # [day]
    if all_invalid:
        errors[:] = np.nan
    true_delays = np.full(errors.size, 10.)  # [day]
    shifts = SimpleNamespace(tsarray=np.column_stack((np.zeros(errors.size), true_delays + errors))[:measured_count],
                             truetsarray=np.column_stack((np.zeros(errors.size), true_delays))[:true_count])
    monkeypatch.setattr(module.pycs3.gen.lc_func, 'applyshifts', apply_shifts)
    monkeypatch.setattr(module.pycs3.sim.draw, 'saveresiduals', Mock())
    monkeypatch.setattr(module.pycs3.sim.draw, 'multidraw', draw_mocks)
    monkeypatch.setattr(module.pycs3.sim.run, 'multirun', optimize_serial)
    monkeypatch.setattr(module.pycs3.sim.run, 'collect', Mock(return_value=shifts))
    if module_name.endswith('parallel'):
        monkeypatch.setattr(module, 'run_multirun_parallel', optimize_parallel)
        monkeypatch.setattr(module, 'random', SimpleNamespace(seed=Mock()))
        monkeypatch.setattr(module.np.random, 'seed', Mock())
    shared = Mock(wraps=mock_catastrophic_fraction)
    monkeypatch.setattr(curve_features, 'mock_catastrophic_fraction', shared)
    assert module.mock_result_counts is mock_result_counts
    shared_counts = Mock(wraps=mock_result_counts)
    monkeypatch.setattr(module, 'mock_result_counts', shared_counts)
    curves = [Curve('A'), Curve('B')]

    result = module.run_pycs3_mocks(
        curves, generative_optimizer=Mock(return_value=object()), generative_optimizer_kwargs=None,
        measurement_optimizer=Mock(), measurement_optimizer_kwargs=None, estimator_name='test',
        destpath=tmp_path / 'run', simset='sim', optset='opt', n=6, npkl=1,
        keep_runresults=True, **thresholds,
    )

    common_count = min(measured_count, true_count)
    shared_counts.assert_called_once()
    np.testing.assert_array_equal(shared_counts.call_args.args[0], np.isfinite(errors[:common_count]))
    assert shared_counts.call_args.args[1:] == (common_count, 6)
    assert result['n_returned'] == common_count
    if all_invalid:
        assert result['status'] == 'no_finite_mock_results'
        assert result['n_finite'] == 0 and result['n_failed_or_missing'] == 6
        assert result['failure_fraction'] == 1.
        shared.assert_not_called()
        return
    assert result['status'] == 'success', result.get('exception_message')
    assert result['n_finite'] == 4 and result['n_failed_or_missing'] == 2
    assert result['failure_fraction'] == 2 / 6
    np.testing.assert_equal(result['catastrophic_fraction'], expected_fraction)
    np.testing.assert_array_equal(result['finite_mask'], [True, True, True, True, False, False][:common_count])
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], errors[:4])
    np.testing.assert_array_equal(shared.call_args.args[1], true_delays[:4])
    assert curves[0].timeshift == curves[1].timeshift == 0.
    accepted = module.passes_mock_diagnostics(result, minimum_finite=4, maximum_failure_fraction=.5)
    assert accepted is (bool(np.isnan(expected_fraction)) or expected_fraction <= .2)


@pytest.mark.parametrize('value', [None, [], 'missing', np.nan, np.inf, -np.inf])
def test_finite_float_preserves_fallback(value):
    assert np.isnan(_finite_float(value))
    assert _finite_float(value, default=-2.0) == -2.0


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize(('changes', 'expected'), [
    ({}, True),
    ({'status': 'failed'}, False),
    ({'n_finite': 39}, False),
    ({'failure_fraction': np.nextafter(.2, np.inf)}, False),
    ({'catastrophic_fraction': np.nextafter(.2, np.inf)}, False),
    ({'catastrophic_fraction': np.nan}, True),
    ({'catastrophic_fraction': np.inf}, True),
    ({'failure_fraction': np.nan}, True),
])
def test_mock_diagnostics_preserve_threshold_boundaries(module_name, changes, expected):
    module = importlib.import_module(f'rubinscssl.{module_name}')
    result = {'status': 'success', 'n_finite': 40, 'failure_fraction': .2, 'catastrophic_fraction': .2}
    result.update(changes)
    original = result.copy()
    assert module.passes_mock_diagnostics(result) is expected
    assert result == original


@pytest.mark.parametrize(('field', 'serial_exception', 'parallel_result'), [
    ('status', KeyError, False),
    ('n_finite', KeyError, False),
    ('failure_fraction', KeyError, False),
    ('catastrophic_fraction', KeyError, True),
])
def test_mock_diagnostics_preserve_missing_field_policies(field, serial_exception, parallel_result):
    serial = importlib.import_module('rubinscssl.pycs3_utils')
    parallel = importlib.import_module('rubinscssl.pycs3_utils_multistart_parallel')
    result = {'status': 'success', 'n_finite': 40, 'failure_fraction': .2, 'catastrophic_fraction': .2}
    del result[field]
    with pytest.raises(serial_exception):
        serial.passes_mock_diagnostics(result)
    assert parallel.passes_mock_diagnostics(result) is parallel_result


def test_mock_diagnostics_preserve_numeric_coercion_and_short_circuit():
    serial = importlib.import_module('rubinscssl.pycs3_utils')
    parallel = importlib.import_module('rubinscssl.pycs3_utils_multistart_parallel')
    result = {'status': 'success', 'n_finite': '40', 'failure_fraction': '0.2', 'catastrophic_fraction': .2}
    with pytest.raises(TypeError):
        serial.passes_mock_diagnostics(result)
    assert parallel.passes_mock_diagnostics(result) is True
    result['status'] = 'failed'
    result['n_finite'] = object()
    assert serial.passes_mock_diagnostics(result) is False
    assert parallel.passes_mock_diagnostics(result) is False


@pytest.mark.parametrize(('module_name', 'coerce'), [
    ('pycs3_utils', False), ('pycs3_utils_multistart_parallel', True),
])
def test_mock_diagnostics_wrappers_share_checks(module_name, coerce, monkeypatch):
    from unittest.mock import Mock
    from rubinscssl.curve_features import passes_mock_diagnostics

    module = importlib.import_module(f'rubinscssl.{module_name}')
    assert module._passes_mock_diagnostics is passes_mock_diagnostics
    shared = Mock(wraps=passes_mock_diagnostics)
    monkeypatch.setattr(module, '_passes_mock_diagnostics', shared)
    result = {'status': 'success', 'n_finite': 5, 'failure_fraction': .5, 'catastrophic_fraction': .3}
    assert module.passes_mock_diagnostics(result, minimum_finite=5, maximum_failure_fraction=.5,
                                         maximum_catastrophic_fraction=.3) is True
    shared.assert_called_once_with(result, minimum_finite=5, maximum_failure_fraction=.5,
                                   maximum_catastrophic_fraction=.3, coerce=coerce)
    result['catastrophic_fraction'] = np.nan
    assert module.passes_mock_diagnostics(result, minimum_finite=5, maximum_failure_fraction=.5,
                                         maximum_catastrophic_fraction=object()) is True


@pytest.mark.parametrize('value', [2, '2', [2, 3], np.array([[2, 3]])])
def test_finite_float_returns_first_scalar(value):
    assert _finite_float(value) == 2.0


@pytest.mark.parametrize('value', [None, [], 'missing', np.nan, np.inf, -np.inf, 2, '2',
                                   [2, 3], np.array([[2, 3]]), np.ma.array([2., 3.], mask=[True, False])])
def test_first_scalar_reuses_conversion_and_preserves_nonfinite_values(value, monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.pycs3_utils as legacy

    try:
        array = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        expected = -2.0
    else:
        expected = float(array[0]) if array.size else -2.0
    assert legacy._finite_float is _finite_float
    shared = Mock(wraps=_finite_float)
    monkeypatch.setattr(legacy, '_finite_float', shared)
    actual = legacy._first_scalar(value, default=-2.0)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    shared.assert_called_once_with(value, -2.0, require_finite=False)


@pytest.mark.parametrize('value', [None, pd.NA, np.nan, pd.NaT])
def test_nullable_bool_retains_missing_values(value):
    assert _nullable_bool(value) is pd.NA


@pytest.mark.parametrize(('value', 'expected'), [(False, False), (0, False), (1, True), ('False', True)])
def test_nullable_bool_preserves_python_truth_values(value, expected):
    assert _nullable_bool(value) is expected


@pytest.mark.parametrize('case', ['empty', 'single', 'mixed', 'duplicates'])
def test_curve_summary_paths_share_filtered_statistics_without_changing_results(case, monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.curve_features as features
    import rubinscssl.pycs3_utils as legacy

    rows = {
        'empty': ([], [], []),
        'single': ([2.], [20.], [0.1]),
        'mixed': ([4., 1., 3., 2., np.nan], [20., 19., 21., 22., 18.], [0.2, 0.1, 0.3, 0., 0.1]),
        'duplicates': ([4., 1., 1., 2.], [20., 19., 21., 22.], [0.2, 0.1, 0.3, 0.4]),
    }
    times, magnitudes, errors = [np.asarray(values, dtype=float) for values in rows[case]]
    originals = [values.copy() for values in (times, magnitudes, errors)]
    valid = np.isfinite(times) & np.isfinite(magnitudes) & np.isfinite(errors) & (errors > 0)
    sorted_times = np.sort(times[valid])
    if len(sorted_times):
        gaps = np.diff(sorted_times)
        expected = {'n': len(sorted_times), 'baseline': float(sorted_times[-1] - sorted_times[0]),
                    'median_cadence': float(np.median(gaps)) if gaps.size else np.nan,
                    'max_gap': float(np.max(gaps)) if gaps.size else np.nan,
                    'median_error': float(np.median(errors[valid])),
                    'median_magnitude': float(np.median(magnitudes[valid]))}
    else:
        expected = {'n': 0, 'baseline': np.nan, 'median_cadence': np.nan, 'max_gap': np.nan,
                    'median_error': np.nan, 'median_magnitude': np.nan}
    shared = Mock(wraps=features._summarize_filtered_curve)
    monkeypatch.setattr(legacy, '_summarize_filtered_curve', shared)
    legacy_result = legacy._summarize_single_curve(times, magnitudes, errors)
    assert list(legacy_result) == list(expected)
    for key in expected:
        np.testing.assert_equal(legacy_result[key], expected[key])
        assert type(legacy_result[key]) is type(expected[key])
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], sorted_times)
    np.testing.assert_array_equal(shared.call_args.args[1], magnitudes[valid])
    np.testing.assert_array_equal(shared.call_args.args[2], errors[valid])

    shared = Mock(wraps=features._summarize_filtered_curve)
    monkeypatch.setattr(features, '_summarize_filtered_curve', shared)
    result = features._summarize_curve(SimpleNamespace(jds=times, mags=magnitudes, magerrs=errors))
    assert list(result) == ['n', 'first_epoch', 'last_epoch', 'baseline', 'median_cadence',
                            'max_gap', 'median_error', 'mean_error', 'median_magnitude']
    for key in expected:
        np.testing.assert_equal(result[key], expected[key])
    assert result['first_epoch'] == sorted_times[0] if len(sorted_times) else np.isnan(result['first_epoch'])
    assert result['last_epoch'] == sorted_times[-1] if len(sorted_times) else np.isnan(result['last_epoch'])
    np.testing.assert_equal(result['mean_error'], float(np.mean(errors[valid])) if len(sorted_times) else np.nan)
    shared.assert_called_once()
    for values, original in zip((times, magnitudes, errors), originals):
        np.testing.assert_array_equal(values, original)


def test_curve_summary_preserves_extreme_error_evaluation_order(monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.curve_features as features

    median = Mock(wraps=np.median)
    monkeypatch.setattr(features.np, 'median', median)
    curve = SimpleNamespace(jds=np.arange(4.0), mags=np.full(4, 1e308),
                            magerrs=np.array([1e-300, 1e-300, 1e308, 1e308]))
    with np.errstate(over='raise'), pytest.raises(FloatingPointError):
        features._summarize_curve(curve)
    assert median.call_count == 2
    np.testing.assert_array_equal(median.call_args_list[1].args[0], curve.magerrs)


def test_legacy_curve_summary_does_not_compute_unused_mean():
    from rubinscssl.pycs3_utils import _summarize_single_curve

    errors = np.array([1e-300, 1e-300, 1e308, 1e308])
    with np.errstate(over='raise'):
        summary = _summarize_single_curve(np.arange(4.0), np.full(4, 20.0), errors)
    assert summary['median_error'] == np.median(errors)
    assert 'mean_error' not in summary


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [False, True])
def test_valid_curve_samples_preserves_original_mask(dtype, masked, monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.curve_features as features
    from tdpy.statistics import photometry_valid_mask

    times = np.array([0., 1., 2., np.nan, 4., 5.], dtype=dtype)
    magnitudes = np.array([20., 21., np.inf, 22., 23., 24.], dtype=dtype)
    errors = np.array([0.1, 0., 0.2, 0.3, -0.1, np.nan], dtype=dtype)
    if masked:
        magnitudes = np.ma.array(magnitudes, mask=[False, True, False, False, False, False])
    originals = [values.copy() for values in (times, magnitudes, errors)]
    expected = (np.isfinite(times) & np.isfinite(magnitudes)
                & np.isfinite(errors) & (errors > 0.0))

    assert features.photometry_valid_mask is photometry_valid_mask
    shared = Mock(wraps=photometry_valid_mask)
    monkeypatch.setattr(features, 'photometry_valid_mask', shared)
    actual = features.valid_curve_samples(times, magnitudes, errors)

    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected)
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
    shared.assert_called_once_with(times, magnitudes, errors)
    for values, original in zip((times, magnitudes, errors), originals):
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize('curve_type', ['observed', 'model'])
def test_legacy_feature_table_reuses_validity_mask_without_changing_results(curve_type, monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.pycs3_utils as legacy
    from rubinscssl.curve_features import valid_curve_samples

    assert legacy.valid_curve_samples is valid_curve_samples
    times = np.array([4., 1., 3., 2.])
    observed = np.array([[20., 22.], [19., 21.], [np.nan, 20.], [22., 23.]])
    model = observed + 0.2
    errors = np.array([[0.2, 0.2], [0.1, 0.0], [0.3, 0.3], [0.4, 0.4]])
    systems = {'lens': {'obs_bands': [np.array(['r'] * 4)], 'obs_times': [times],
                        'obs_start': [100.], 'obs_mag': [observed], 'model_mag': [model],
                        'obs_mag_error': [errors]}}
    original = lambda time, magnitude, error: (
        np.isfinite(time) & np.isfinite(magnitude) & np.isfinite(error) & (error > 0.0)
    )
    monkeypatch.setattr(legacy, 'valid_curve_samples', original)
    expected = legacy.build_light_curve_feature_table(systems, curve_type=curve_type, bands=('r',))
    shared = Mock(wraps=valid_curve_samples)
    monkeypatch.setattr(legacy, 'valid_curve_samples', shared)

    actual = legacy.build_light_curve_feature_table(systems, curve_type=curve_type, bands=('r',))

    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.loc[0, 'n_A'] == 3 and actual.loc[0, 'n_B'] == 3
    assert actual.loc[0, 'n_shared'] == 2
    assert shared.call_count == 4


@pytest.mark.parametrize('redshift', [np.nan, np.inf, -np.inf, [], 'invalid', [0.5]])
def test_legacy_feature_table_preserves_scalar_metadata(redshift, monkeypatch):
    import rubinscssl.pycs3_utils as legacy

    systems = {'lens': {'obs_bands': [np.array(['r'] * 3)], 'obs_times': [np.arange(3.)],
                        'obs_start': [100.], 'obs_mag': [np.array([[20., 21.], [21., 22.], [22., 23.]])],
                        'obs_mag_error': [np.ones((3, 2))], 'z_lens': redshift}}
    shared = legacy._first_scalar

    def original(value, default=np.nan):
        try:
            array = np.asarray(value, dtype=float).ravel()
        except (TypeError, ValueError):
            return default
        return float(array[0]) if array.size else default

    monkeypatch.setattr(legacy, '_first_scalar', original)
    expected = legacy.build_light_curve_feature_table(systems, bands=('r',))
    monkeypatch.setattr(legacy, '_first_scalar', shared)
    actual = legacy.build_light_curve_feature_table(systems, bands=('r',))

    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.loc[0, 'feature_status'] == 'success'


@pytest.mark.parametrize(('module_name', 'mode'), [
    ('pycs3_utils', 'serial'),
    ('pycs3_utils_multistart_parallel', 'single_start'),
    ('pycs3_utils_multistart_parallel', 'multistart'),
])
def test_fit_initial_result_preserves_validation_failure_schema(module_name, mode, monkeypatch):
    from unittest.mock import Mock
    from rubinscssl.curve_features import initial_fit_result

    module = importlib.import_module(f'rubinscssl.{module_name}')
    monkeypatch.setattr(module, 'perf_counter', lambda: 10.)
    assert module.initial_fit_result is initial_fit_result
    shared = Mock(wraps=initial_fit_result)
    monkeypatch.setattr(module, 'initial_fit_result', shared)
    optimizer = Mock()
    if mode == 'multistart':
        result = module.safe_run_pycs3_dual_multistart(
            [], optimizer=optimizer, estimator_name='test', maximum_shift='30',
            number_of_starts='4', selection_mode='consensus',
        )
    else:
        result = module.safe_run_pycs3_dual([], optimizer=optimizer, estimator_name='test')
    keys = ['estimator']
    if mode != 'serial':
        keys += ['optimizer_mode']
        assert result['optimizer_mode'] == mode
    keys += ['status', 'converged', 'delay', 'timeshift_A', 'timeshift_B', 'fit_metric']
    if mode == 'serial':
        keys += ['n_A', 'n_B', 'n_valid_A', 'n_valid_B']
        assert [result[key] for key in keys[-4:]] == [0, 0, 0, 0]
    elif mode == 'multistart':
        keys += ['maximum_shift', 'number_of_starts_requested', 'number_of_starts_converged',
                 'selected_start_delay', 'selected_candidate_delay', 'selection_mode_requested',
                 'selection_mode_used', 'candidate_start_delays', 'candidate_delays',
                 'candidate_fit_metrics', 'candidate_statuses']
        assert result['maximum_shift'] == 30. and result['number_of_starts_requested'] == 4
        assert result['selection_mode_requested'] == 'consensus'
    keys += ['warning_count', 'warnings', 'failure_stage', 'exception_type', 'exception_message',
             'traceback', 'runtime_seconds']
    assert list(result) == keys
    assert result['status'] == 'validation_failed' and result['failure_stage'] == 'validation'
    assert result['converged'] is False and result['warnings'] == [] and result['runtime_seconds'] == 0.
    optimizer.assert_not_called()
    if mode == 'serial':
        shared.assert_called_once_with('test')
    elif mode == 'single_start':
        shared.assert_called_once_with('test', optimizer_mode='single_start')
    else:
        shared.assert_called_once_with('test', optimizer_mode='multistart', maximum_shift='30',
                                       number_of_starts='4', selection_mode='consensus')


def test_initial_fit_result_preserves_multistart_conversion_and_independent_lists():
    from rubinscssl.curve_features import initial_fit_result

    options = dict(optimizer_mode='multistart', maximum_shift='30', number_of_starts='4',
                   selection_mode='consensus')
    first, second = initial_fit_result('test', **options), initial_fit_result('test', **options)
    for key in ('warnings', 'candidate_start_delays', 'candidate_delays', 'candidate_fit_metrics',
                'candidate_statuses'):
        first[key].append('first')
        assert second[key] == []
    with pytest.raises(TypeError):
        initial_fit_result('test', **{**options, 'maximum_shift': None})
    with pytest.raises(TypeError):
        initial_fit_result('test', **{**options, 'number_of_starts': None})


@pytest.mark.parametrize(('module_name', 'pathway', 'limit', 'sequential'), [
    ('pycs3_utils', 'fit', 8, True), ('pycs3_utils', 'mocks', 10, True),
    ('pycs3_utils_multistart_parallel', 'fit', 10, False),
    ('pycs3_utils_multistart_parallel', 'multistart', 10, False),
    ('pycs3_utils_multistart_parallel', 'mocks', 12, False),
])
def test_runner_preserves_failure_record_and_traceback_limit(module_name, pathway, limit, sequential,
                                                             tmp_path, monkeypatch):
    from unittest.mock import Mock
    from rubinscssl.curve_features import record_run_failure

    module = importlib.import_module(f'rubinscssl.{module_name}')
    formatter = Mock(return_value='synthetic traceback')
    optimizer = Mock()
    assert module.record_run_failure is record_run_failure
    shared = Mock(wraps=record_run_failure)
    monkeypatch.setattr(module, 'record_run_failure', shared)
    monkeypatch.setattr(module.traceback, 'format_exc', formatter)
    if pathway == 'mocks':
        result = module.run_pycs3_mocks(
            [], generative_optimizer=optimizer, generative_optimizer_kwargs=None,
            measurement_optimizer=optimizer, measurement_optimizer_kwargs=None,
            estimator_name='test', destpath=tmp_path / 'unused', simset='sim', optset='opt',
        )
    else:
        runner = module.safe_run_pycs3_dual_multistart if pathway == 'multistart' else module.safe_run_pycs3_dual
        result = runner([], optimizer=optimizer, estimator_name='test')
    assert result['status'] == 'validation_failed' and result['failure_stage'] == 'validation'
    assert result['exception_type'] == 'ValueError'
    assert result['traceback'] == 'synthetic traceback'
    formatter.assert_called_once_with(limit=limit)
    shared.assert_called_once()
    assert shared.call_args.args[0] is result and isinstance(shared.call_args.args[1], ValueError)
    assert shared.call_args.args[2] == 'validation'
    assert callable(shared.call_args.kwargs['format_traceback'])
    assert shared.call_args.kwargs['traceback_limit'] == limit
    assert shared.call_args.kwargs.get('sequential', False) is sequential
    optimizer.assert_not_called()
    assert not (tmp_path / 'unused').exists()


def test_failure_record_preserves_traceback_context_and_atomic_update():
    import traceback
    from unittest.mock import Mock
    from rubinscssl.curve_features import record_run_failure

    result = {'status': 'before'}
    try:
        raise ValueError('synthetic failure')
    except ValueError as exception:
        record_run_failure(result, exception, 'optimization', format_traceback=traceback.format_exc,
                           traceback_limit=10)
    assert result['status'] == 'optimization_failed'
    assert result['exception_type'] == 'ValueError' and result['exception_message'] == 'synthetic failure'
    assert 'ValueError: synthetic failure' in result['traceback']

    class InvalidMessage(Exception):
        def __str__(self):
            raise RuntimeError('cannot format')

    original = result.copy()
    formatter = Mock()
    with pytest.raises(RuntimeError, match='cannot format'):
        record_run_failure(result, InvalidMessage(), 'validation', format_traceback=formatter, traceback_limit=12)
    assert result == original
    formatter.assert_not_called()


def test_failure_record_sequential_preserves_partial_updates():
    from unittest.mock import Mock
    from rubinscssl.curve_features import record_run_failure

    class InvalidMessage(Exception):
        def __str__(self):
            raise RuntimeError('cannot format')

    result = {'status': 'before', 'exception_message': 'old', 'traceback': 'old'}
    formatter = Mock()
    with pytest.raises(RuntimeError, match='cannot format'):
        record_run_failure(result, InvalidMessage(), 'validation', format_traceback=formatter,
                           traceback_limit=8, sequential=True)
    assert result == {'status': 'validation_failed', 'exception_message': 'old', 'traceback': 'old',
                      'failure_stage': 'validation', 'exception_type': 'InvalidMessage'}
    formatter.assert_not_called()

    formatter.side_effect = RuntimeError('traceback failed')
    with pytest.raises(RuntimeError, match='traceback failed'):
        record_run_failure(result, ValueError('bad input'), 'optimization', format_traceback=formatter,
                           traceback_limit=10, sequential=True)
    assert result == {'status': 'optimization_failed', 'exception_message': 'bad input', 'traceback': 'old',
                      'failure_stage': 'optimization', 'exception_type': 'ValueError'}
    formatter.assert_called_once_with(limit=10)


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize('pathway', ['fit', 'mocks'])
def test_runner_finalizes_warnings_and_runtime_on_failure(module_name, pathway, tmp_path, monkeypatch):
    import warnings
    from unittest.mock import Mock
    from rubinscssl.curve_features import finalize_run_result

    module = importlib.import_module(f'rubinscssl.{module_name}')
    assert module.finalize_run_result is finalize_run_result
    shared = Mock(wraps=finalize_run_result)
    monkeypatch.setattr(module, 'finalize_run_result', shared)

    class Curve:
        def __init__(self, name):
            self.jds = np.array([0., 1., 2.])
            self.mags = np.array([20., 21., 22.])
            self.magerrs = np.array([.1, .2, .3])
            self.object = name
            self.timeshift = 0.

        def resetshifts(self):
            self.timeshift = 0.

    def apply_shifts(curves, *, timeshifts, magshifts):
        for curve, shift in zip(curves, timeshifts):
            curve.timeshift = shift

    def optimize(curves):
        warnings.warn('first warning', UserWarning)
        warnings.warn('second warning', RuntimeWarning)
        if pathway == 'fit':
            raise ValueError('synthetic optimizer failure')
        return object()

    clock = Mock(side_effect=[10., 12.5])
    monkeypatch.setattr(module, 'perf_counter', clock)
    monkeypatch.setattr(module.pycs3.gen.lc_func, 'applyshifts', apply_shifts)
    curves = [Curve('A'), Curve('B')]
    if pathway == 'fit':
        result = module.safe_run_pycs3_dual(curves, optimizer=optimize, estimator_name='test')
        expected_stage = 'optimization'
    else:
        monkeypatch.setattr(module.pycs3.sim.draw, 'saveresiduals', Mock(side_effect=RuntimeError('synthetic stop')))
        result = module.run_pycs3_mocks(
            curves, generative_optimizer=optimize, generative_optimizer_kwargs=None,
            measurement_optimizer=Mock(), measurement_optimizer_kwargs=None,
            estimator_name='test', destpath=tmp_path / 'run', simset='sim', optset='opt',
        )
        expected_stage = 'saving_residuals'

    assert result['status'] == f'{expected_stage}_failed' and result['failure_stage'] == expected_stage
    assert result['warnings'] == ['UserWarning: first warning', 'RuntimeWarning: second warning']
    assert result['warning_count'] == 2 and result['runtime_seconds'] == 2.5
    assert clock.call_count == 2
    shared.assert_called_once()
    assert shared.call_args.args[0] is result and shared.call_args.args[2] == 10.
    assert callable(shared.call_args.args[3])
    assert curves[0].timeshift == curves[1].timeshift == 0.


def test_runner_finalization_formats_warnings_before_reading_clock():
    from unittest.mock import Mock
    from rubinscssl.curve_features import finalize_run_result

    class InvalidMessage:
        def __str__(self):
            raise ValueError('bad warning')

    result = {'warnings': ['original'], 'warning_count': 1, 'runtime_seconds': 9.}
    clock = Mock(return_value=12.)
    with pytest.raises(ValueError, match='bad warning'):
        finalize_run_result(result, [SimpleNamespace(category=UserWarning, message=InvalidMessage())], 10., clock)
    assert result == {'warnings': ['original'], 'warning_count': 1, 'runtime_seconds': 9.}
    clock.assert_not_called()


@pytest.mark.parametrize(('module_name', 'pathway'), [
    ('pycs3_utils', 'fit'), ('pycs3_utils', 'mocks'),
    ('pycs3_utils_multistart_parallel', 'fit'),
])
def test_curve_validation_reuses_shared_mask_before_optimization(module_name, pathway, tmp_path, monkeypatch):
    from unittest.mock import Mock
    from rubinscssl.curve_features import valid_curve_samples

    module = importlib.import_module(f'rubinscssl.{module_name}')
    assert module.valid_curve_samples is valid_curve_samples
    curves = [SimpleNamespace(jds=[0., 1., 2.], mags=[1., np.nan, 1.], magerrs=[0.1, 0.1, 0.], object='A'),
              SimpleNamespace(jds=[0., 1., 2.], mags=[1., 1., 1.], magerrs=[0.1, 0.2, 0.], object='B')]
    def fail_optimizer(*args, **kwargs):
        pytest.fail('Optimizer must not run for insufficient valid points')

    def run():
        if pathway == 'mocks':
            return module.run_pycs3_mocks(
                curves, generative_optimizer=fail_optimizer, generative_optimizer_kwargs=None,
                measurement_optimizer=fail_optimizer, measurement_optimizer_kwargs=None,
                estimator_name='test', destpath=tmp_path / 'unused', simset='sim', optset='opt',
            )
        return module.safe_run_pycs3_dual(curves, optimizer=fail_optimizer, estimator_name='test')

    original = lambda time, magnitude, error: (
        np.isfinite(time) & np.isfinite(magnitude) & np.isfinite(error) & (error > 0.0)
    )
    monkeypatch.setattr(module, 'valid_curve_samples', original)
    expected = run()
    shared = Mock(wraps=valid_curve_samples)
    monkeypatch.setattr(module, 'valid_curve_samples', shared)
    actual = run()

    expected.pop('runtime_seconds')
    actual.pop('runtime_seconds')
    assert actual == expected
    assert actual['status'] == 'insufficient_finite_points'
    assert actual['n_valid_A'] == 1 and actual['n_valid_B'] == 2
    assert shared.call_count == 2
    for call, curve in zip(shared.call_args_list, curves):
        for value, reference in zip(call.args, (curve.jds, curve.mags, curve.magerrs)):
            np.testing.assert_array_equal(value, reference)
    assert not (tmp_path / 'unused').exists()


@pytest.mark.parametrize(('module_name', 'pathway'), [
    ('pycs3_utils', 'fit'), ('pycs3_utils', 'mocks'),
    ('pycs3_utils_multistart_parallel', 'fit'), ('pycs3_utils_multistart_parallel', 'mocks'),
])
def test_curve_validation_preserves_second_curve_failure_state(module_name, pathway, tmp_path):
    from unittest.mock import Mock

    module = importlib.import_module(f'rubinscssl.{module_name}')
    optimizer = Mock()
    curves = [SimpleNamespace(jds=[0., 1.], mags=[1., 2.], magerrs=[.1, .2], object='A'),
              SimpleNamespace(jds=[0., 1.], mags=[1.], magerrs=[.1, .2], object='B')]
    if pathway == 'mocks':
        result = module.run_pycs3_mocks(
            curves, generative_optimizer=optimizer, generative_optimizer_kwargs=None,
            measurement_optimizer=optimizer, measurement_optimizer_kwargs=None,
            estimator_name='test', destpath=tmp_path / 'unused', simset='sim', optset='opt',
        )
    else:
        result = module.safe_run_pycs3_dual(curves, optimizer=optimizer, estimator_name='test')
    message = 'Curve B has inconsistent array lengths'
    if module_name == 'pycs3_utils' and pathway == 'fit':
        message += ': times=2, magnitudes=1, errors=2'
    assert result['status'] == 'validation_failed' and result['failure_stage'] == 'validation'
    assert result['exception_type'] == 'ValueError' and result['exception_message'] == message + '.'
    if module_name == 'pycs3_utils':
        assert result['n_valid_A'] == 2 and result['n_valid_B'] == 0
    elif pathway == 'mocks':
        assert result['n_valid_A'] == result['n_valid_B'] == 0
    else:
        assert 'n_valid_A' not in result and 'n_valid_B' not in result
    optimizer.assert_not_called()
    assert not (tmp_path / 'unused').exists()


@pytest.mark.parametrize(('module_name', 'pathway', 'message'), [
    ('pycs3_utils', 'fit', 'Curve A has inconsistent array lengths: times=2, magnitudes=1, errors=2.'),
    ('pycs3_utils', 'mocks', 'Curve A has inconsistent array lengths.'),
    ('pycs3_utils_multistart_parallel', 'fit', 'Curve A has inconsistent array lengths.'),
])
def test_curve_validation_rejects_mismatched_lengths_before_mask(module_name, pathway, message, tmp_path, monkeypatch):
    from unittest.mock import Mock

    module = importlib.import_module(f'rubinscssl.{module_name}')
    mask = Mock()
    optimizer = Mock()
    monkeypatch.setattr(module, 'valid_curve_samples', mask)
    curves = [SimpleNamespace(jds=[0., 1.], mags=[1.], magerrs=[0.1, 0.1])] * 2
    if pathway == 'mocks':
        result = module.run_pycs3_mocks(
            curves, generative_optimizer=optimizer, generative_optimizer_kwargs=None,
            measurement_optimizer=optimizer, measurement_optimizer_kwargs=None,
            estimator_name='test', destpath=tmp_path / 'unused', simset='sim', optset='opt',
        )
    else:
        result = module.safe_run_pycs3_dual(curves, optimizer=optimizer, estimator_name='test')

    assert result['exception_type'] == 'ValueError'
    assert result['exception_message'] == message
    assert result['failure_stage'] == 'validation'
    mask.assert_not_called()
    optimizer.assert_not_called()
    assert not (tmp_path / 'unused').exists()


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
def test_curve_validation_reuses_shared_mask_for_successful_fit(module_name, monkeypatch):
    from unittest.mock import Mock
    from rubinscssl.curve_features import aligned_curve_arrays, valid_curve_samples

    module = importlib.import_module(f'rubinscssl.{module_name}')

    class Curve:
        def __init__(self, name):
            self.jds = np.array([0., 1., 2.])
            self.mags = np.array([20., 21., 22.])
            self.magerrs = np.array([0.1, 0.2, 0.3])
            self.object = name
            self.timeshift = 0.0

        def resetshifts(self):
            self.timeshift = 0.0

    def apply_shifts(curves, *, timeshifts, magshifts):
        for curve, shift in zip(curves, timeshifts):
            curve.timeshift = shift

    def optimize(curves):
        curves[1].timeshift = 1.5
        return SimpleNamespace(lastr2nostab=2.0)

    optimizer = Mock(side_effect=optimize)
    monkeypatch.setattr(module.pycs3.gen.lc_func, 'applyshifts', apply_shifts)
    assert module.aligned_curve_arrays is aligned_curve_arrays
    shared_arrays = Mock(wraps=aligned_curve_arrays)
    monkeypatch.setattr(module, 'aligned_curve_arrays', shared_arrays)
    curves = [Curve('A'), Curve('B')]
    original = lambda time, magnitude, error: (
        np.isfinite(time) & np.isfinite(magnitude) & np.isfinite(error) & (error > 0.0)
    )
    monkeypatch.setattr(module, 'valid_curve_samples', original)
    expected = module.safe_run_pycs3_dual(curves, optimizer=optimizer, estimator_name='test')
    shared = Mock(wraps=valid_curve_samples)
    monkeypatch.setattr(module, 'valid_curve_samples', shared)

    actual = module.safe_run_pycs3_dual(curves, optimizer=optimizer, estimator_name='test')

    expected.pop('runtime_seconds')
    actual.pop('runtime_seconds')
    assert actual == expected
    assert actual['status'] == 'success' and actual['delay'] == 1.5
    assert optimizer.call_count == 2 and shared.call_count == 2
    assert shared_arrays.call_count == 4
    for call, curve, label in zip(shared_arrays.call_args_list, curves * 2, ('A', 'B', 'A', 'B')):
        assert call.args == (curve, label)
        assert call.kwargs == ({'detailed_error': True} if module_name == 'pycs3_utils' else {})
    assert curves[0].timeshift == curves[1].timeshift == 0.0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('container', ['array', 'list', 'unmasked', 'empty'])
def test_aligned_curve_arrays_preserve_numpy_conversion(dtype, container):
    from rubinscssl.curve_features import aligned_curve_arrays

    columns = [np.array([1., np.nan, 3.], dtype=dtype) for _ in range(3)]
    if container == 'list':
        columns = [values.tolist() for values in columns]
    elif container == 'unmasked':
        columns[1] = np.ma.array(columns[1], mask=False)
    elif container == 'empty':
        columns = [values[:0] for values in columns]
    curve = SimpleNamespace(jds=columns[0], mags=columns[1], magerrs=columns[2])
    actual = aligned_curve_arrays(curve, 'A')
    for values, expected in zip(actual, columns):
        reference = np.asarray(expected, dtype=float)
        np.testing.assert_equal(values, reference)
        assert type(values) is type(reference) and values.dtype == reference.dtype


@pytest.mark.parametrize('field', ['jds', 'mags', 'magerrs'])
@pytest.mark.parametrize('mask', [[False, True, False], [True, True, True]])
@pytest.mark.parametrize('reader', ['aligned', 'summary'])
def test_curve_readers_reject_masked_columns_before_conversion(field, mask, reader):
    from rubinscssl.curve_features import aligned_curve_arrays

    columns = {'jds': np.array([0., 1., 2.]), 'mags': np.array([20., 21., 22.]),
               'magerrs': np.array([.1, .2, .3])}
    columns[field] = np.ma.array(columns[field], mask=mask)
    original = columns[field].copy()
    curve = SimpleNamespace(**columns)
    with pytest.raises(ValueError, match=f'Light-curve {field} contains masked observations'):
        aligned_curve_arrays(curve, 'A') if reader == 'aligned' else _curve_arrays(curve)
    np.testing.assert_array_equal(columns[field].data, original.data)
    np.testing.assert_array_equal(np.ma.getmaskarray(columns[field]), np.ma.getmaskarray(original))


def test_feature_table_reports_masked_observations_without_dropping_system():
    good = SimpleNamespace(jds=np.array([0., 1., 2.]), mags=np.array([20., 21., 22.]),
                           magerrs=np.array([.1, .2, .3]))
    masked = SimpleNamespace(jds=np.ma.array([0., 1., 2.], mask=[False, True, False]),
                             mags=good.mags.copy(), magerrs=good.magerrs.copy())
    systems = {'lens': {'system_status': 'success', 'r': {'band_status': 'success',
                'model_lcs': [good, good], 'lcs': [masked, good]}}}
    table = build_light_curve_feature_table_from_lcs(systems, bands=['r']).set_index('curve_type')
    assert table.loc['model', 'feature_status'] == 'success'
    assert table.loc['observed', 'feature_status'] == 'feature_extraction_failed'
    assert table.loc['observed', 'feature_exception_type'] == 'ValueError'
    assert table.loc['observed', 'feature_exception_message'] == 'Light-curve jds contains masked observations.'
    np.testing.assert_array_equal(np.ma.getmaskarray(masked.jds), [False, True, False])


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize('pathway', ['fit', 'mocks'])
@pytest.mark.parametrize('field', ['jds', 'mags', 'magerrs'])
@pytest.mark.parametrize('mask', [[False, True, False], [True, True, True]])
def test_runners_reject_masked_observations_before_optimization(module_name, pathway, field, mask, tmp_path, monkeypatch):
    from unittest.mock import Mock

    module = importlib.import_module(f'rubinscssl.{module_name}')
    columns = {'jds': np.array([0., 1., 2.]), 'mags': np.array([20., 21., 22.]),
               'magerrs': np.array([.1, .2, .3])}
    columns[field] = np.ma.array(columns[field], mask=mask)
    original = columns[field].copy()
    curves = [SimpleNamespace(**columns, object='A'),
              SimpleNamespace(jds=[0., 1., 2.], mags=[20., 21., 22.], magerrs=[.1, .2, .3], object='B')]
    optimizer = Mock()
    selected = Mock()
    monkeypatch.setattr(module, 'valid_curve_samples', selected)
    if pathway == 'mocks':
        result = module.run_pycs3_mocks(
            curves, generative_optimizer=optimizer, generative_optimizer_kwargs=None,
            measurement_optimizer=optimizer, measurement_optimizer_kwargs=None,
            estimator_name='test', destpath=tmp_path / 'unused', simset='sim', optset='opt',
        )
    else:
        result = module.safe_run_pycs3_dual(curves, optimizer=optimizer, estimator_name='test')
    assert result['status'] == 'validation_failed' and result['failure_stage'] == 'validation'
    assert result['exception_type'] == 'ValueError'
    assert result['exception_message'] == f'Light-curve {field} contains masked observations.'
    selected.assert_not_called()
    optimizer.assert_not_called()
    assert not (tmp_path / 'unused').exists()
    np.testing.assert_array_equal(columns[field].data, original.data)
    np.testing.assert_array_equal(np.ma.getmaskarray(columns[field]), np.ma.getmaskarray(original))


def test_curve_arrays_filter_sort_and_leave_original_arrays_unchanged(monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.curve_features as features

    shared = Mock(wraps=features.valid_curve_samples)
    monkeypatch.setattr(features, 'valid_curve_samples', shared)
    aligned = Mock(wraps=features.aligned_curve_arrays)
    monkeypatch.setattr(features, 'aligned_curve_arrays', aligned)
    curve = SimpleNamespace(
        jds=np.array([4.0, 1.0, 3.0, 2.0, np.nan, 6.0, 7.0]),
        mags=np.array([20.0, 19.0, 21.0, 22.0, 20.0, np.nan, 20.0]),
        magerrs=np.array([0.2, 0.1, 0.3, 0.0, 0.1, 0.1, np.inf]),
    )
    originals = [array.copy() for array in (curve.jds, curve.mags, curve.magerrs)]

    arrays = _curve_arrays(curve)
    shared.assert_called_once()
    aligned.assert_called_once_with(curve, None, summary_error=True)
    for actual, expected in zip(arrays, ([1.0, 3.0, 4.0], [19.0, 21.0, 20.0], [0.1, 0.3, 0.2])):
        np.testing.assert_array_equal(actual, expected)
    for actual, original in zip((curve.jds, curve.mags, curve.magerrs), originals):
        np.testing.assert_array_equal(actual, original)

    summary = _summarize_curve(curve)
    assert summary == pytest.approx({
        'n': 3,
        'first_epoch': 1.0,
        'last_epoch': 4.0,
        'baseline': 3.0,
        'median_cadence': 1.5,
        'max_gap': 2.0,
        'median_error': 0.2,
        'mean_error': 0.2,
        'median_magnitude': 20.0,
    })


def test_curve_arrays_reject_inconsistent_lengths():
    curve = SimpleNamespace(jds=[1.0], mags=[], magerrs=[0.1])
    with pytest.raises(ValueError, match=r'^Light-curve arrays have inconsistent lengths: 1, 0, 1\.$'):
        _curve_arrays(curve)


@pytest.mark.parametrize(('options', 'expected'), [
    ({}, 'Curve A has inconsistent array lengths.'),
    ({'detailed_error': True}, 'Curve A has inconsistent array lengths: times=1, magnitudes=0, errors=1.'),
    ({'summary_error': True}, 'Light-curve arrays have inconsistent lengths: 1, 0, 1.'),
])
def test_aligned_curve_arrays_preserves_length_error_styles(options, expected):
    from rubinscssl.curve_features import aligned_curve_arrays

    curve = SimpleNamespace(jds=[1.0], mags=[], magerrs=[0.1])
    with pytest.raises(ValueError) as error:
        aligned_curve_arrays(curve, 'A', **options)
    assert str(error.value) == expected


def test_empty_curve_summary_retains_all_columns():
    summary = _summarize_curve(SimpleNamespace(jds=[], mags=[], magerrs=[]))
    assert summary.pop('n') == 0
    assert set(summary) == {
        'first_epoch', 'last_epoch', 'baseline', 'median_cadence',
        'max_gap', 'median_error', 'mean_error', 'median_magnitude',
    }
    assert all(np.isnan(value) for value in summary.values())


def test_single_epoch_curve_summary_retains_zero_baseline():
    summary = _summarize_curve(SimpleNamespace(jds=[2.0], mags=[20.0], magerrs=[0.1]))
    assert summary['n'] == 1
    assert summary['first_epoch'] == summary['last_epoch'] == 2.0
    assert summary['baseline'] == 0.0
    assert np.isnan(summary['median_cadence'])
    assert np.isnan(summary['max_gap'])


def test_feature_table_preserves_curve_types_full_baselines_and_missing_rows():
    first_curve = SimpleNamespace(jds=[4.0, 1.0, 3.0], mags=[20.0, 19.0, 21.0], magerrs=[0.2, 0.1, 0.3])
    second_curve = SimpleNamespace(jds=[2.0, 3.0, 5.0], mags=[22.0, 21.0, 23.0], magerrs=[0.2, 0.2, 0.2])
    systems = {
        'valid': {
            'system_status': 'success', 'time_delay': [1.0, 3.0],
            'z_lens': [0.5], 'z_source': 1.0, 'einstein_radius': 2.0,
            'r': {'band_status': 'success', 'model_lcs': [first_curve, second_curve], 'lcs': [first_curve, second_curve]},
        },
        'failed': {'system_status': 'failed'},
    }

    table = build_light_curve_feature_table_from_lcs(systems, bands=['r', 'g'])

    assert len(table) == 8
    assert not table.duplicated(['system_id', 'band', 'curve_type']).any()
    successful = table[table['feature_status'].eq('success')]
    assert set(successful['curve_type']) == {'model', 'observed'}
    for _, row in successful.iterrows():
        for column, expected in {
            'n_A': 3, 'n_B': 3, 'n_min': 3, 'n_max': 3, 'n_total': 6,
            'n_shared': 1, 'shared_fraction': 1 / 3,
            'baseline_A': 3.0, 'baseline_B': 3.0, 'baseline_min': 3.0,
            'overlap_baseline': 2.0, 'median_cadence': 1.5, 'max_gap': 2.0,
            'median_error': 0.2, 'median_image_contrast': 2.0,
            'points_per_100_days': 150.0, 'delay_to_overlap_ratio': 1.0,
            'true_delay_feature': 2.0, 'z_lens': 0.5,
        }.items():
            assert row[column] == pytest.approx(expected)
    assert table['feature_status'].value_counts().to_dict() == {
        'success': 2, 'band_unavailable': 2, 'system_unavailable': 4,
    }


@pytest.mark.parametrize(
    ('curves', 'status'),
    [
        ([SimpleNamespace(jds=[], mags=[], magerrs=[])], 'invalid_curve_pair'),
        ([SimpleNamespace(jds=[1.0], mags=[], magerrs=[0.1])] * 2, 'feature_extraction_failed'),
    ],
)
def test_feature_table_retains_invalid_pairs_and_extraction_errors(curves, status):
    systems = {'failed': {'system_status': 'success', 'r': {
        'band_status': 'success', 'model_lcs': curves, 'lcs': curves,
    }}}

    table = build_light_curve_feature_table_from_lcs(systems, bands=['r'])

    assert len(table) == 2
    assert table['feature_status'].tolist() == [status, status]
    if status == 'feature_extraction_failed':
        assert table['feature_exception_type'].tolist() == ['ValueError', 'ValueError']


def test_feature_table_rejects_repeated_bands_and_preserves_empty_input():
    assert build_light_curve_feature_table_from_lcs({}).empty
    with pytest.raises(ValueError, match='not unique'):
        build_light_curve_feature_table_from_lcs({'failed': {}}, bands=['r', 'r'])


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
def test_fitting_modules_reexport_the_shared_curve_helpers(module_name):
    pytest.importorskip('pycs3')
    module = importlib.import_module(f'rubinscssl.{module_name}')
    for helper in (
        _finite_float, _nullable_bool, _curve_arrays, _summarize_curve,
        build_light_curve_feature_table_from_lcs,
        flatten_baseline_results, add_population_derived_columns,
        build_population_analysis_tables, summarize_band_performance,
        binary_feature_correlations, continuous_error_correlations,
        classify_mock_measurement_success, add_estimator_agreement,
        _as_float, _flatten_mock_row, build_mock_measurement_table,
        save_successful_time_delay_systems,
    ):
        assert getattr(module, helper.__name__) is helper


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize(('run_result', 'truth', 'expected'), [
    ({'converged': False}, 10., (False, np.nan, np.nan, np.nan, np.nan, False)),
    ({'converged': True, 'delay': np.nan}, 10., (False, np.nan, np.nan, np.nan, np.nan, False)),
    ({'converged': True, 'delay': 1.}, np.inf, (False, np.nan, np.nan, np.nan, np.nan, False)),
    ({'converged': True, 'delay': 0.5}, 0., (True, 0.5, 0.5, np.nan, 1., True)),
    ({'converged': True, 'delay': 21.}, 20., (True, 1., 1., .05, 1., True)),
    ({'converged': True, 'delay': 18.}, 20., (True, -2., 2., .1, 1., False)),
    ({'converged': True, 'delay': -104.}, -100., (True, -4., 4., .04, 5., True)),
])
def test_delay_recovery_preserves_results(module_name, run_result, truth, expected):
    pytest.importorskip('pycs3')
    module = importlib.import_module(f'rubinscssl.{module_name}')
    original = run_result.copy()
    result = module.assess_delay_recovery(run_result, truth)
    keys = ('assessable', 'delay_error', 'absolute_delay_error', 'relative_delay_error', 'tolerance', 'accurate')
    np.testing.assert_equal(tuple(result[key] for key in keys), expected)
    assert list(result) == ['assessable', 'true_delay', 'delay_error', 'absolute_delay_error',
                            'relative_delay_error', 'tolerance', 'accurate']
    assert type(result['true_delay']) is float
    assert type(result['assessable']) is type(result['accurate']) is bool
    assert run_result == original


def test_delay_recovery_preserves_missing_delay_policies():
    pytest.importorskip('pycs3')
    serial = importlib.import_module('rubinscssl.pycs3_utils')
    parallel = importlib.import_module('rubinscssl.pycs3_utils_multistart_parallel')
    with pytest.raises(KeyError, match='delay'):
        serial.assess_delay_recovery({'converged': True}, 1.)
    result = parallel.assess_delay_recovery({'converged': True}, 1.)
    assert result['assessable'] is False and result['accurate'] is False
    assert np.isnan(result['delay_error'])


@pytest.mark.parametrize(('module_name', 'require_delay'), [
    ('pycs3_utils', True), ('pycs3_utils_multistart_parallel', False),
])
@pytest.mark.parametrize(('absolute_tolerance', 'relative_tolerance'), [(0., 0.), (.25, .2)])
def test_delay_recovery_wrappers_share_assessment(module_name, require_delay, absolute_tolerance,
                                                  relative_tolerance, monkeypatch):
    pytest.importorskip('pycs3')
    from unittest.mock import Mock
    from rubinscssl.curve_features import assess_delay_recovery

    module = importlib.import_module(f'rubinscssl.{module_name}')
    assert module._assess_delay_recovery is assess_delay_recovery
    shared = Mock(wraps=assess_delay_recovery)
    monkeypatch.setattr(module, '_assess_delay_recovery', shared)
    run_result = {'converged': True, 'delay': 12.}
    result = module.assess_delay_recovery(run_result, 10., absolute_tolerance=absolute_tolerance,
                                          relative_tolerance=relative_tolerance)
    tolerance = max(absolute_tolerance, relative_tolerance * 10.)
    assert result['tolerance'] == tolerance and result['accurate'] is (2. <= tolerance)
    shared.assert_called_once_with(run_result, 10., absolute_tolerance=absolute_tolerance,
                                   relative_tolerance=relative_tolerance, require_delay=require_delay)


@pytest.mark.parametrize(('mode', 'metric', 'expected_index', 'expected_mode'), [
    ('consensus', 1.0, 4, 'consensus'),
    ('hybrid', 1.0, 3, 'hybrid'),
    ('metric', np.nan, 4, 'consensus_metric_unavailable'),
])
def test_multistart_cluster_spread_preserves_selection(mode, metric, expected_index, expected_mode, monkeypatch):
    pytest.importorskip('pycs3')
    from unittest.mock import Mock
    from scipy.stats import median_abs_deviation
    from rubinscssl import pycs3_utils_multistart_parallel as module
    from tdpy.numerics import robust_scatter

    delays = [8.0, 8.5, 9.0, 0.0, 0.25, 0.5]
    candidates = [dict(delay=delay, fit_metric=metric) for delay in delays]
    original = [candidate.copy() for candidate in candidates]
    assert module.robust_scatter is robust_scatter
    shared = Mock(wraps=robust_scatter)
    monkeypatch.setattr(module, 'robust_scatter', shared)
    selected, selected_mode = module._select_multistart_index(
        candidates, selection_mode=mode, consensus_tolerance_days=1.0,
    )
    assert (selected, selected_mode) == (expected_index, expected_mode)
    assert candidates == original
    assert shared.call_count == 2
    for call in shared.call_args_list:
        assert call.kwargs == {'scale': 1.0, 'nan_policy': 'propagate'}
        values = call.args[0]
        assert robust_scatter(values, scale=1.0, nan_policy='propagate') == median_abs_deviation(values)


def test_multistart_spread_uses_shared_helper():
    pytest.importorskip('pycs3')
    import subprocess
    import sys

    code = '''
import numpy as np
from scipy.stats import median_abs_deviation
import tdpy.numerics
assert callable(tdpy.numerics.robust_scatter)
from rubinscssl.pycs3_utils_multistart_parallel import robust_scatter, _select_multistart_index
values = np.array([0., .25, .5])
assert robust_scatter(values, scale=1.0, nan_policy='propagate') == median_abs_deviation(values)
candidates = [dict(delay=value, fit_metric=1.) for value in [8., 8.5, 9., 0., .25, .5]]
assert _select_multistart_index(candidates, selection_mode='consensus', consensus_tolerance_days=1.) == (4, 'consensus')
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_feature_table_accepts_real_pycs3_curves():
    pytest.importorskip('pycs3')
    from pycs3.gen.lc_func import factory

    curve = factory(np.array([1.0, 2.0, 3.0]), np.array([20.0, 21.0, 20.0]), np.array([0.1, 0.1, 0.1]))
    systems = {'valid': {'system_status': 'success', 'r': {
        'band_status': 'success', 'model_lcs': [curve, curve], 'lcs': [curve, curve],
    }}}

    table = build_light_curve_feature_table_from_lcs(systems, bands=['r'])

    assert table['feature_status'].tolist() == ['success', 'success']
    assert table['n_shared'].tolist() == [3, 3]
    assert table['baseline_min'].tolist() == [2.0, 2.0]


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
def test_population_tables_retain_all_failed_systems_without_feature_columns(module_name):
    pytest.importorskip('pycs3')
    module = importlib.import_module(f'rubinscssl.{module_name}')
    systems = {'failed': {'system_status': 'failed'}}
    results = {'spline': [{'system_id': 'failed', 'band': 'r', 'true_delay': 2.0}]}

    tables = module.build_population_analysis_tables(systems, results)

    analysis = tables['analysis']
    assert len(analysis) == 2
    assert analysis['feature_status'].tolist() == ['system_unavailable'] * 2
    assert not analysis['available'].any()
    assert not analysis['usable'].any()
    assert analysis[['n_min', 'overlap_baseline', 'median_cadence', 'max_gap', 'median_error']].isna().all().all()
    summary = tables['band_summary']
    assert summary['n_rows'].tolist() == [1, 1]
    assert summary['n_available'].tolist() == [0, 0]
    assert summary['n_accurate'].tolist() == [0, 0]


@pytest.mark.parametrize('systems', [{}, {'failed': {'system_status': 'failed'}}])
@pytest.mark.parametrize('results', [{}, {'spline': []}, {'spline': [], 'regdiff': []}])
def test_population_tables_accept_empty_estimator_workloads(systems, results):
    tables = build_population_analysis_tables(systems, results)

    assert set(tables) == {'results', 'features', 'analysis', 'band_summary'}
    assert tables['results'].empty
    assert tables['analysis'].empty
    assert tables['band_summary'].empty
    assert {'system_id', 'band', 'curve_type', 'estimator', 'accurate'} <= set(tables['results'])
    assert {'available', 'usable', 'n_min', 'log10_n_min_plus1'} <= set(tables['analysis'])
    assert {'n_available', 'n_accurate', 'rmse_delay'} <= set(tables['band_summary'])
    assert len(tables['features']) == 6 * len(systems)


def test_empty_result_and_summary_tables_keep_nonempty_column_order():
    nonempty_results = flatten_baseline_results([{'system_id': 'failed', 'band': 'r'}], estimator='spline')
    empty_results = flatten_baseline_results([], estimator='spline')
    assert empty_results.columns.tolist() == nonempty_results.columns.tolist()
    nonempty = build_population_analysis_tables(
        {'failed': {'system_status': 'failed'}},
        {'spline': [{'system_id': 'failed', 'band': 'r'}]},
    )['band_summary']
    assert summarize_band_performance(pd.DataFrame()).columns.tolist() == nonempty.columns.tolist()


def test_mixed_population_preserves_counts_and_conditioned_success_fractions():
    curve = SimpleNamespace(jds=[1.0, 2.0, 3.0], mags=[20.0] * 3, magerrs=[0.1] * 3)
    valid_system = {
        'system_status': 'success', 'time_delay': [0.0, 2.0],
        'r': {'band_status': 'success', 'lcs': [curve, curve], 'model_lcs': [curve, curve]},
    }
    systems = {
        'fitted': valid_system,
        'unattempted': valid_system,
        'failed': {'system_status': 'failed'},
    }
    fitted = {
        'system_id': 'fitted', 'band': 'r', 'true_delay': 2.0,
        'model_spline_results': {'converged': True, 'delay': 2.5},
        'model_spline_assessment': {'assessable': True, 'accurate': True},
        'observed_spline_results': {'converged': True, 'delay': 5.0},
        'observed_spline_assessment': {'assessable': True, 'accurate': False},
    }
    results = {'spline': [
        fitted,
        {'system_id': 'unattempted', 'band': 'r'},
        {'system_id': 'failed', 'band': 'r'},
        {'system_id': 'fitted', 'band': 'g'},
    ]}

    tables = build_population_analysis_tables(systems, results)

    assert len(tables['analysis']) == 8
    summary = tables['band_summary'].set_index(['curve_type', 'band'])
    for curve_type, accurate, error in [('model', 1, 0.5), ('observed', 0, 3.0)]:
        row = summary.loc[(curve_type, 'r')]
        assert row['n_rows'] == 3
        assert row['n_available'] == 2
        assert row['n_attempted'] == row['n_assessable'] == 1
        assert row['n_accurate'] == accurate
        assert row['attempted_fraction_given_available'] == 0.5
        assert row['assessable_fraction_given_attempted'] == 1.0
        assert row['accuracy_fraction_given_assessable'] == accurate
        assert row['end_to_end_accurate_fraction'] == accurate / 2
        assert row['median_abs_delay_error'] == error
        assert row['rmse_delay'] == error
        assert summary.loc[(curve_type, 'g'), 'n_available'] == 0


def test_derived_columns_do_not_mutate_the_input_analysis_table():
    original = pd.DataFrame({
        'feature_status': ['success'], 'accurate': [True], 'assessable': [True],
        'n_min': ['3'], 'overlap_baseline': ['2'], 'median_cadence': ['1'],
        'max_gap': ['1'], 'median_error': ['0.1'], 'true_delay': ['2'],
        'abs_delay_error': ['0.5'],
    })
    snapshot = original.copy(deep=True)

    derived = add_population_derived_columns(original)

    pd.testing.assert_frame_equal(original, snapshot)
    assert derived.loc[0, 'log10_n_min_plus1'] == pytest.approx(np.log10(4.0))
    assert derived.loc[0, 'log10_abs_delay_error_plus'] == pytest.approx(np.log10(0.5))


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize('kind', ['binary', 'continuous'])
@pytest.mark.parametrize('constant', ['feature', 'target'])
def test_feature_correlations_skip_constant_inputs_without_warnings(module_name, kind, constant):
    pytest.importorskip('pycs3')
    module = importlib.import_module(f'rubinscssl.{module_name}')
    target = 'outcome' if kind == 'binary' else 'abs_delay_error'
    frame = pd.DataFrame({
        'feature': [1.0, 2.0, 3.0, 4.0],
        'outcome': [False, True, False, True],
        'abs_delay_error': [1.0, 3.0, 2.0, 4.0],
    })
    frame['feature' if constant == 'feature' else target] = 1.0
    function = module.binary_feature_correlations if kind == 'binary' else module.continuous_error_correlations
    kwargs = {'outcome': 'outcome'} if kind == 'binary' else {}

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        table = function(frame, features=['feature'], **kwargs)

    assert table.empty
    assert {'feature', 'n', 'p_value_naive'} <= set(table.columns)


@pytest.mark.parametrize('kind', ['binary', 'continuous'])
@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
def test_shared_correlations_match_scipy_for_valid_pairs_and_absolute_sorting(kind, module_name):
    from scipy.stats import pointbiserialr, spearmanr

    pytest.importorskip('pycs3')
    module = importlib.import_module(f'rubinscssl.{module_name}')
    frame = pd.DataFrame({
        'linear': [1.0, 2.0, 3.0, 4.0, 5.0, np.inf],
        'inverse': [5.0, 4.0, 3.0, 2.0, 1.0, np.nan],
        'mixed': [4.0, 1.0, 3.0, 2.0, 5.0, 10.0],
        'outcome': [False, False, True, True, True, True],
        'abs_delay_error': [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
    })
    features = ['mixed', 'linear', 'inverse']
    target = 'outcome' if kind == 'binary' else 'abs_delay_error'
    correlation_column = 'correlation' if kind == 'binary' else 'spearman_r'
    if kind == 'binary':
        table = module.binary_feature_correlations(frame, features=features, outcome=target)
    else:
        table = module.continuous_error_correlations(frame, features=features)

    assert len(table) == 3
    magnitudes = table[correlation_column].abs().to_numpy()
    assert np.all(magnitudes[:-1] >= magnitudes[1:])
    for _, row in table.iterrows():
        pairs = frame[[row['feature'], target]].replace([np.inf, -np.inf], np.nan).dropna()
        if kind == 'binary':
            expected = pointbiserialr(pairs[target].astype(int), pairs[row['feature']].astype(float))
        else:
            expected = spearmanr(pairs[row['feature']].astype(float), pairs[target].astype(float))
        assert row['n'] == len(pairs)
        assert row[correlation_column] == pytest.approx(expected.statistic)
        assert row['p_value_naive'] == pytest.approx(expected.pvalue)


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
@pytest.mark.parametrize('empty', [False, True])
def test_mock_classifier_retains_sparse_inputs_without_selecting_them(module_name, empty):
    pytest.importorskip('pycs3')
    module = importlib.import_module(f'rubinscssl.{module_name}')
    table = pd.DataFrame() if empty else pd.DataFrame({'mock_status': ['not_run']}, index=['pending'])
    original = table.copy(deep=True)

    classified = module.classify_mock_measurement_success(table)

    pd.testing.assert_frame_equal(table, original)
    pd.testing.assert_index_equal(classified.index, table.index)
    for column in ('mock_calibrated', 'measured_successfully', 'constrained', 'validated_success'):
        assert classified[column].dtype == bool
        assert not classified[column].any()
    assert classified.attrs['selection_criteria']['minimum_finite_mocks'] == 400
    if not empty:
        assert classified['selection_reason'].tolist() == ['observed_delay_not_assessable']


@pytest.fixture
def mock_measurement():
    return {
        'system_id': 'lens', 'band': 'r', 'estimator': 'spline',
        'mock_status': 'success', 'production_status': 'success',
        'production_calibrated': True, 'production_n_finite': 500,
        'observed_mock_failure_fraction': 0.05,
        'observed_mock_catastrophic_fraction': 0.05,
        'observed_mock_total_error': 2.0, 'observed_delay_raw': 20.0,
        'relative_uncertainty_measured': 0.1, 'delay_significance': 10.0,
        'assessable': True, 'accurate': True, 'truth_residual_raw': 1.0,
    }


@pytest.mark.parametrize(
    ('column', 'value', 'reason'),
    [
        ('mock_status', 'failed', 'production_mock_calibration_failed'),
        ('production_status', 'failed', 'production_mock_calibration_failed'),
        ('production_calibrated', False, 'production_mock_calibration_failed'),
        ('production_n_finite', 399, 'production_mock_calibration_failed'),
        ('observed_mock_failure_fraction', 0.21, 'production_mock_calibration_failed'),
        ('observed_mock_catastrophic_fraction', 0.21, 'production_mock_calibration_failed'),
        ('relative_uncertainty_measured', 0.21, 'relative_uncertainty_too_large'),
        ('delay_significance', 2.9, 'delay_not_significantly_nonzero'),
        ('accurate', False, 'inaccurate_against_simulation_truth'),
        ('truth_residual_raw', 4.1, 'truth_outside_calibrated_interval'),
        ('assessable', False, 'observed_delay_not_assessable'),
        ('observed_delay_raw', np.nan, 'observed_delay_not_assessable'),
    ],
)
def test_mock_classifier_preserves_each_rejection_condition(mock_measurement, column, value, reason):
    mock_measurement[column] = value
    table = pd.DataFrame([mock_measurement], index=['lens-row'])

    classified = classify_mock_measurement_success(table)

    assert not classified.loc['lens-row', 'validated_success']
    assert classified.loc['lens-row', 'selection_reason'] == reason


@pytest.mark.parametrize('missing', [
    'production_n_finite', 'observed_mock_failure_fraction',
    'observed_mock_catastrophic_fraction', 'observed_mock_total_error',
    'observed_delay_raw', 'relative_uncertainty_measured', 'delay_significance',
    'truth_residual_raw', 'assessable', 'accurate', 'mock_status',
])
def test_mock_classifier_does_not_select_rows_with_missing_required_evidence(mock_measurement, missing):
    del mock_measurement[missing]
    table = pd.DataFrame([mock_measurement], index=['missing-evidence'])

    classified = classify_mock_measurement_success(table)

    assert not classified.loc['missing-evidence', 'validated_success']


def test_mock_classifier_selects_complete_rows_and_preserves_input(mock_measurement):
    table = pd.DataFrame([mock_measurement], index=['complete'])
    original = table.copy(deep=True)

    classified = classify_mock_measurement_success(table)

    pd.testing.assert_frame_equal(table, original)
    assert classified.loc['complete', 'mock_calibrated']
    assert classified.loc['complete', 'constrained']
    assert classified.loc['complete', 'validated_success']
    assert classified.loc['complete', 'selection_reason'] == 'selected'


def test_mock_classifier_accepts_numeric_strings_and_inclusive_boundaries(mock_measurement):
    mock_measurement.update(
        production_n_finite='400', observed_mock_failure_fraction='0.20',
        observed_mock_catastrophic_fraction='0.20', observed_mock_total_error='2',
        observed_delay_raw='10', relative_uncertainty_measured='0.20',
        delay_significance='5', truth_residual_raw='4',
    )

    classified = classify_mock_measurement_success(pd.DataFrame([mock_measurement]))

    assert classified.loc[0, 'validated_success']


def test_mock_classifier_allows_explicit_opt_out_of_truth_requirements(mock_measurement):
    del mock_measurement['accurate']
    del mock_measurement['truth_residual_raw']

    classified = classify_mock_measurement_success(
        pd.DataFrame([mock_measurement]),
        require_baseline_accuracy=False, require_truth_coverage=False,
    )

    assert classified.loc[0, 'validated_success']
    assert not classified.attrs['selection_criteria']['require_truth_coverage']


@pytest.mark.parametrize('maximum_sigma', [0.5, 2.0])
def test_estimator_agreement_preserves_pairs_singletons_and_unconstrained_rows(maximum_sigma, monkeypatch):
    from unittest.mock import Mock
    import rubinscssl.curve_features as features
    from tdpy.numerics import quadrature_pair

    table = pd.DataFrame({
        'system_id': ['pair', 'pair', 'single', 'unconstrained'],
        'band': ['r'] * 4, 'estimator': ['spline', 'regdiff', 'spline', 'spline'],
        'constrained': [True, True, True, False],
        'observed_delay_raw': [20.0, 24.0, 22.0, 30.0],
        'observed_mock_total_error': [3.0, 4.0, 2.0, 1.0],
    })
    original = table.copy(deep=True)
    assert features.quadrature_pair is quadrature_pair
    monkeypatch.setattr(features, 'quadrature_pair', lambda first, second: np.sqrt(first**2 + second**2))
    expected = add_estimator_agreement(table, maximum_disagreement_sigma=maximum_sigma)
    shared = Mock(wraps=quadrature_pair)
    monkeypatch.setattr(features, 'quadrature_pair', shared)
    agreement = add_estimator_agreement(table, maximum_disagreement_sigma=maximum_sigma)

    shared.assert_called_once()
    pd.testing.assert_frame_equal(agreement, expected)
    pd.testing.assert_frame_equal(table, original)
    assert len(agreement) == len(table)
    pair = agreement[agreement['system_id'].eq('pair')]
    np.testing.assert_allclose(pair['estimator_disagreement_sigma'], 0.8)
    assert pair['estimators_agree'].tolist() == [0.8 <= maximum_sigma] * 2
    assert agreement.loc[agreement['system_id'].ne('pair'), 'estimator_disagreement_sigma'].isna().all()


@pytest.mark.parametrize('classified', [False, True])
def test_empty_mock_selection_flows_through_estimator_agreement(classified):
    table = pd.DataFrame()
    if classified:
        table = classify_mock_measurement_success(table)
    original = table.copy(deep=True)

    agreement = add_estimator_agreement(table)

    pd.testing.assert_frame_equal(table, original)
    assert agreement.empty
    assert agreement['estimator_disagreement_sigma'].dtype == float
    assert agreement['estimators_agree'].dtype == bool
    assert set(table.columns) <= set(agreement.columns)


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
def test_mock_measurements_without_known_truth_keep_measured_uncertainties(module_name):
    pytest.importorskip('pycs3')
    module = importlib.import_module(f'rubinscssl.{module_name}')
    analysis = pd.DataFrame([{
        'system_id': 'observed', 'band': 'r', 'estimator': 'spline',
        'curve_type': 'observed', 'estimated_delay': 20.0, 'assessable': True,
    }])
    original = analysis.copy(deep=True)
    mocks = {'spline': [{
        'system_id': 'observed', 'band': 'r', 'mock_status': 'success',
        'observed_delay_raw': 20.0, 'observed_mock_total_error': 2.0,
    }]}

    measured = module.build_mock_measurement_table(analysis, mocks)

    pd.testing.assert_frame_equal(analysis, original)
    assert measured.loc[0, 'relative_uncertainty_measured'] == 0.1
    assert measured.loc[0, 'delay_significance'] == 10.0
    assert measured.loc[0, 'ci68_low'] == 18.0
    assert measured.loc[0, 'ci68_high'] == 22.0
    assert measured[['relative_uncertainty_true', 'truth_residual_raw', 'truth_pull_raw']].isna().all().all()
    assert not measured[['truth_covered_68', 'truth_covered_95']].any().any()


@pytest.fixture
def completed_mock_run():
    return {
        'system_id': 'observed', 'band': 'r', 'mock_status': 'success',
        'diagnostic_result': {'status': 'success', 'n_finite': 40},
        'production_result': {
            'status': 'success', 'calibrated': True, 'n_finite': 500,
            'median_bias': 1.0, 'random_error': 1.5, 'total_error': 2.0,
            'failure_fraction': 0.1, 'catastrophic_fraction': 0.05,
        },
    }


@pytest.mark.parametrize('value', [None, 'missing', np.nan, np.inf, -np.inf, [], [1, 2]])
def test_scalar_float_conversion_keeps_fallback_semantics(value):
    assert np.isnan(_as_float(value))
    assert _as_float(value, default=-2.0) == -2.0


@pytest.mark.parametrize('value', [2, '2', np.float64(2), np.array(2)])
def test_scalar_float_conversion_accepts_finite_scalar_values(value):
    assert _as_float(value) == 2.0


@pytest.mark.parametrize('summary_bias', [None, 0.5])
def test_flatten_mock_row_prefers_finite_summary_then_production_fallback(completed_mock_run, summary_bias):
    completed_mock_run['observed_mock_bias'] = summary_bias

    flattened = _flatten_mock_row(completed_mock_run, 'spline')

    assert flattened['observed_mock_bias'] == (1.0 if summary_bias is None else summary_bias)
    assert flattened['observed_mock_random_error'] == 1.5
    assert flattened['observed_mock_total_error'] == 2.0
    assert flattened['observed_mock_failure_fraction'] == 0.1
    assert flattened['observed_mock_catastrophic_fraction'] == 0.05
    assert flattened['production_n_finite'] == 500
    assert flattened['diagnostic_n_finite'] == 40
    assert flattened['estimator'] == 'spline'


@pytest.mark.parametrize('raw_delay', [None, 25.0])
def test_mock_measurement_bias_precision_and_intervals_preserve_baseline_fallback(completed_mock_run, raw_delay):
    completed_mock_run['observed_delay_raw'] = raw_delay
    analysis = pd.DataFrame([{
        'system_id': 'observed', 'band': 'r', 'estimator': 'spline',
        'curve_type': 'observed', 'estimated_delay': 20.0,
        'assessable': True, 'accurate': True, 'true_delay': 22.0,
    }])
    expected_delay = 20.0 if raw_delay is None else raw_delay

    measured = build_mock_measurement_table(analysis, {'spline': [completed_mock_run]})

    row = measured.iloc[0]
    assert row['observed_delay_raw'] == expected_delay
    assert row['observed_delay_bias_corrected'] == expected_delay - 1.0
    assert row['relative_uncertainty_measured'] == pytest.approx(2.0 / expected_delay)
    assert row['relative_uncertainty_true'] == pytest.approx(2.0 / 22.0)
    assert row['delay_significance'] == expected_delay / 2.0
    assert row['truth_residual_raw'] == expected_delay - 22.0
    assert row['truth_pull_raw'] == (expected_delay - 22.0) / 2.0
    for label, width in [('68', 2.0), ('95', 3.92)]:
        assert row[f'ci{label}_low'] == pytest.approx(expected_delay - width)
        assert row[f'ci{label}_high'] == pytest.approx(expected_delay + width)
        assert bool(row[f'truth_covered_{label}']) == (abs(expected_delay - 22.0) <= width)


def test_observed_only_measurement_can_use_truth_independent_selection(completed_mock_run):
    analysis = pd.DataFrame([{
        'system_id': 'observed', 'band': 'r', 'estimator': 'spline',
        'curve_type': 'observed', 'estimated_delay': 20.0, 'assessable': True,
    }])

    measured = build_mock_measurement_table(analysis, {'spline': [completed_mock_run]})
    simulation_selection = classify_mock_measurement_success(measured)
    observed_selection = classify_mock_measurement_success(
        measured, require_baseline_accuracy=False, require_truth_coverage=False,
    )
    agreement = add_estimator_agreement(observed_selection)

    assert not simulation_selection.loc[0, 'validated_success']
    assert observed_selection.loc[0, 'constrained']
    assert observed_selection.loc[0, 'validated_success']
    assert observed_selection.loc[0, 'selection_reason'] == 'selected'
    assert np.isnan(agreement.loc[0, 'estimator_disagreement_sigma'])


@pytest.mark.parametrize('mock_runs', [{}, {'spline': []}])
def test_empty_mock_construction_flows_through_selection_and_agreement(mock_runs):
    measured = build_mock_measurement_table(pd.DataFrame(), mock_runs)
    classified = classify_mock_measurement_success(measured)
    agreement = add_estimator_agreement(classified)

    assert measured.empty
    assert classified.empty
    assert agreement.empty
    assert 'estimators_agree' in agreement


def test_mock_measurements_reject_duplicate_system_band_estimator_keys(completed_mock_run):
    analysis = pd.DataFrame([{
        'system_id': 'observed', 'band': 'r', 'estimator': 'spline',
        'curve_type': 'observed', 'true_delay': 22.0,
    }])
    with pytest.raises(pd.errors.MergeError):
        build_mock_measurement_table(analysis, {'spline': [completed_mock_run] * 2})


@pytest.mark.parametrize('module_name', ['pycs3_utils', 'pycs3_utils_multistart_parallel'])
def test_successful_system_export_round_trips_all_artifact_contents(module_name, tmp_path, monkeypatch):
    import builtins
    from unittest.mock import Mock
    import rubinscssl.curve_features as features
    from tdpy.serialization import write_pickle

    pytest.importorskip('pycs3')
    module = importlib.import_module(f'rubinscssl.{module_name}')
    assert features.write_pickle is write_pickle
    shared = Mock(wraps=write_pickle)
    monkeypatch.setattr(features, 'write_pickle', shared)
    systems = {1: {'redshift': 0.5, 'samples': np.array([1.0, 2.0])}, 2: {'redshift': 1.0}}
    selection = pd.DataFrame({
        'system_id': [1, 2], 'band': ['r', 'g'], 'estimator': ['spline', 'regdiff'],
        'validated_success': [True, False], 'coords': [(1.0, 2.0), (3.0, 4.0)],
    })
    selection.attrs['selection_criteria'] = {'minimum_finite_mocks': 400}
    original = selection.copy(deep=True)

    paths = module.save_successful_time_delay_systems(systems, selection, tmp_path)
    assert shared.call_count == 2
    for call, key in zip(shared.call_args_list, ('systems_pickle', 'system_ids_pickle')):
        assert call.args[0] == paths[key]
        assert call.kwargs == {'protocol': pickle.HIGHEST_PROTOCOL, 'narrator': builtins.print}
        print(f"Reading from {paths[key]}...")
        assert paths[key].read_bytes() == pickle.dumps(call.args[1], protocol=pickle.HIGHEST_PROTOCOL)

    assert set(paths) == {
        'measurements_pickle', 'measurements_csv', 'systems_pickle',
        'system_ids_pickle', 'criteria_json', 'band_r', 'estimator_spline',
    }
    print(f"Reading from {paths['measurements_pickle']}...")
    measurements = pd.read_pickle(paths['measurements_pickle'])
    pd.testing.assert_frame_equal(measurements, selection.iloc[[0]].reset_index(drop=True))
    print(f"Reading from {paths['measurements_csv']}...")
    csv = pd.read_csv(paths['measurements_csv'])
    pd.testing.assert_frame_equal(csv, measurements.drop(columns=['coords']))
    for key in ('band_r', 'estimator_spline'):
        print(f'Reading from {paths[key]}...')
        pd.testing.assert_frame_equal(pd.read_pickle(paths[key]), measurements)
    print(f"Reading from {paths['systems_pickle']}...")
    with paths['systems_pickle'].open('rb') as stream:
        restored = pickle.load(stream)
    assert set(restored) == {1}
    assert restored[1]['redshift'] == 0.5
    np.testing.assert_array_equal(restored[1]['samples'], systems[1]['samples'])
    assert restored[1]['successful_time_delay_measurements'] == [{
        'system_id': 1, 'band': 'r', 'estimator': 'spline', 'validated_success': True,
    }]
    print(f"Reading from {paths['system_ids_pickle']}...")
    with paths['system_ids_pickle'].open('rb') as stream:
        assert pickle.load(stream) == [1]
    print(f"Reading from {paths['criteria_json']}...")
    criteria = json.loads(paths['criteria_json'].read_text())
    assert criteria == {
        'minimum_finite_mocks': 400, 'selection_column': 'validated_success',
        'n_selected_measurements': 1, 'n_selected_systems': 1,
    }
    pd.testing.assert_frame_equal(selection, original)
    assert 'successful_time_delay_measurements' not in systems[1]


@pytest.mark.parametrize('per_band', [False, True])
@pytest.mark.parametrize('per_estimator', [False, True])
def test_export_options_and_narration_match_the_returned_artifacts(tmp_path, capsys, per_band, per_estimator):
    selection = pd.DataFrame({
        'system_id': [1], 'band': ['r'], 'estimator': ['spline'],
        'validated_success': [True],
    })

    paths = save_successful_time_delay_systems(
        {1: {'redshift': 0.5}}, selection, tmp_path, file_stem='chosen',
        save_per_band=per_band, save_per_estimator=per_estimator,
    )

    assert capsys.readouterr().out.splitlines() == [f'Writing to {path}...' for path in paths.values()]
    assert ('band_r' in paths) == per_band
    assert ('estimator_spline' in paths) == per_estimator
    assert all(path.name.startswith('chosen_') for path in paths.values())
    assert set(tmp_path.iterdir()) == set(paths.values())


def test_empty_classification_exports_empty_tables_catalog_ids_and_counts(tmp_path):
    selection = classify_mock_measurement_success(pd.DataFrame())

    paths = save_successful_time_delay_systems({}, selection, tmp_path)

    assert len(paths) == 5
    print(f"Reading from {paths['measurements_pickle']}...")
    measurements = pd.read_pickle(paths['measurements_pickle'])
    assert measurements.empty
    assert {'system_id', 'band', 'estimator', 'validated_success'} <= set(measurements)
    print(f"Reading from {paths['measurements_csv']}...")
    csv = pd.read_csv(paths['measurements_csv'])
    assert csv.empty
    assert csv.columns.tolist() == measurements.columns.tolist()
    for key, expected in [('systems_pickle', {}), ('system_ids_pickle', [])]:
        print(f'Reading from {paths[key]}...')
        with paths[key].open('rb') as stream:
            assert pickle.load(stream) == expected
    print(f"Reading from {paths['criteria_json']}...")
    criteria = json.loads(paths['criteria_json'].read_text())
    assert criteria['n_selected_measurements'] == 0
    assert criteria['n_selected_systems'] == 0
    assert criteria['minimum_finite_mocks'] == 400


def test_export_preserves_custom_selection_column_and_nullable_flags(tmp_path):
    selection = pd.DataFrame({
        'system_id': [1, 2, 3], 'band': ['r', 'r', 'r'],
        'estimator': ['spline', 'spline', 'spline'],
        'keep': pd.array([True, False, pd.NA], dtype='boolean'),
    })

    paths = save_successful_time_delay_systems(
        {1: {'redshift': 0.5}, 2: {}, 3: {}}, selection, tmp_path,
        selection_column='keep', save_per_band=False, save_per_estimator=False,
    )

    print(f"Reading from {paths['measurements_pickle']}...")
    assert pd.read_pickle(paths['measurements_pickle'])['system_id'].tolist() == [1]
    print(f"Reading from {paths['criteria_json']}...")
    assert json.loads(paths['criteria_json'].read_text())['selection_column'] == 'keep'


def test_export_rejects_missing_selection_before_creating_outputs(tmp_path):
    with pytest.raises(KeyError, match='Missing selection column'):
        save_successful_time_delay_systems({}, pd.DataFrame(), tmp_path / 'unused')
    assert list(tmp_path.iterdir()) == []
