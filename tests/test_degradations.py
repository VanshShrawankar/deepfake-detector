import numpy as np
import pytest

from eval.degradations import CODECS, Codec, Noise, Resample, build_degradation

SR = 16000
RNG = np.random.default_rng


def speechlike(n=SR * 2):
    """Harmonics of a gliding pitch. A fixed pitch would make delays ambiguous."""
    t = np.arange(n) / SR
    phase = 2 * np.pi * (110 * t + 30 * t**2)
    wave = sum(np.sin(k * phase) / k for k in range(1, 15))
    return (0.1 * wave * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t) * np.sin(2 * np.pi * .7 * t))
            ).astype(np.float32)


@pytest.mark.parametrize("codec", sorted(CODECS))
def test_codecs_change_audio_but_keep_length_and_timing(codec):
    wave = speechlike()
    out = Codec(codec)(wave, SR, RNG(0))
    assert out.shape == wave.shape and out.dtype == np.float32
    assert not np.allclose(out, wave, atol=1e-4)
    lag = np.argmax(np.correlate(out, wave[1000:-1000], "valid")) - 1000
    assert abs(lag) <= 32  # within 2 ms


@pytest.mark.parametrize("snr", [0, 10, 20])
@pytest.mark.parametrize("color", ["pink", "white"])
def test_noise_hits_requested_snr(snr, color):
    wave = speechlike()
    noise = Noise(snr, color)(wave, SR, RNG(0)) - wave
    assert 10 * np.log10(np.mean(wave**2) / np.mean(noise**2)) == pytest.approx(snr, abs=0.1)


def test_resampling_removes_the_upper_band():
    out = Resample(8000)(RNG(0).standard_normal(SR).astype(np.float32), SR, RNG(0))
    power = np.abs(np.fft.rfft(out)) ** 2  # 1 Hz per bin
    assert power[4500:].mean() < 1e-3 * power[:3500].mean()


def test_chain_is_deterministic_for_a_given_seed():
    chain = build_degradation([{"type": "noise", "snr_db": 15}, {"type": "codec", "codec": "gsm"}])
    a, b = (chain(speechlike(), SR, RNG(3)) for _ in range(2))
    assert np.array_equal(a, b)


def test_new_recording_changes_keep_length_and_level(tmp_path):
    import soundfile as sf
    from eval.degradations import build_degradation
    rng = np.random.default_rng(0)
    wave = (np.sin(np.arange(16000) / 7) * 0.3).astype(np.float32)
    sf.write(tmp_path / "room.wav", np.r_[1.0, rng.standard_normal(800) * np.exp(-np.arange(800) / 200)], 8000)
    for steps in ([{"type": "reverb", "rt60": 0.5}], [{"type": "reverb", "folder": str(tmp_path)}],
                  [{"type": "eq", "db": 6}], [{"type": "gain", "db": 12}], [{"type": "gain", "db": -12}]):
        done = build_degradation(steps)(wave, 16000, rng)
        assert done.shape == wave.shape and done.dtype == np.float32 and np.abs(done).max() <= 1.0 + 1e-6
        assert not np.allclose(done, wave)
    assert np.isclose(np.sqrt(np.mean(build_degradation([{"type": "eq"}])(wave, 16000, rng) ** 2)),
                      np.sqrt(np.mean(wave ** 2)), rtol=1e-3)


def test_extra_dataset_weight_only_scales_that_dataset():
    from data.adapters import Utterance
    from train.train import BalancedLoss
    items = [Utterance(None, label, {"dataset": d, "speaker": "s"}) for d in ("a", "b") for label in (0, 1, 1)]
    plain, heavier = BalancedLoss(items), BalancedLoss(items, dataset_weights={"b": 2.0})
    assert all(heavier.weights["b", y] == 2 * plain.weights["b", y] for y in (0, 1))
    assert all(heavier.weights["a", y] == plain.weights["a", y] for y in (0, 1))
