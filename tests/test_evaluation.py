"""Tests for voice model evaluation framework."""

from podcast_ai.evaluation.benchmark import VoiceBenchmarkResult, VoiceBenchmarkRunner
from podcast_ai.evaluation.test_passage import BENCHMARK_PASSAGE


class TestBenchmarkResult:
    def test_default_values(self):
        result = VoiceBenchmarkResult(model_name="test")
        assert result.voice_similarity == 0.0
        assert result.naturalness_mos == 0.0
        assert not result.passed_thresholds

    def test_passing_thresholds(self):
        result = VoiceBenchmarkResult(
            model_name="test",
            voice_similarity=0.80,
            naturalness_mos=4.0,
        )
        assert result.passed_thresholds

    def test_failing_similarity(self):
        result = VoiceBenchmarkResult(
            model_name="test",
            voice_similarity=0.50,
            naturalness_mos=4.0,
        )
        assert not result.passed_thresholds

    def test_error_fails_thresholds(self):
        result = VoiceBenchmarkResult(
            model_name="test",
            voice_similarity=0.90,
            naturalness_mos=4.5,
            error="model crashed",
        )
        assert not result.passed_thresholds


class TestBenchmarkRunner:
    def test_create_runner(self, tmp_path):
        runner = VoiceBenchmarkRunner(
            test_passage=BENCHMARK_PASSAGE,
            reference_audio=None,
            output_dir=tmp_path / "benchmark",
        )
        assert runner.test_passage == BENCHMARK_PASSAGE
        assert len(runner.synthesizers) == 0

    def test_print_report(self, tmp_path):
        runner = VoiceBenchmarkRunner(
            test_passage="test",
            reference_audio=None,
            output_dir=tmp_path,
        )
        results = [
            VoiceBenchmarkResult(
                model_name="model_a",
                voice_similarity=0.85,
                naturalness_mos=4.2,
                inference_speed_cps=120,
            ),
            VoiceBenchmarkResult(
                model_name="model_b",
                voice_similarity=0.55,
                naturalness_mos=3.1,
                inference_speed_cps=80,
            ),
        ]
        # Should not raise
        runner.print_report(results)

    def test_save_report(self, tmp_path):
        runner = VoiceBenchmarkRunner(
            test_passage="test",
            reference_audio=None,
            output_dir=tmp_path,
        )
        results = [
            VoiceBenchmarkResult(model_name="test_model", voice_similarity=0.75),
        ]
        report_path = tmp_path / "report.json"
        runner.save_report(results, report_path)
        assert report_path.exists()


class TestBenchmarkPassage:
    def test_passage_length(self):
        words = BENCHMARK_PASSAGE.split()
        # Should be roughly 300 words (±50)
        assert 200 <= len(words) <= 400

    def test_passage_contains_key_elements(self):
        # Rhetorical question
        assert "?" in BENCHMARK_PASSAGE
        # Quoted source (Cassius Dio)
        assert "Cassius Dio" in BENCHMARK_PASSAGE
        # Self-deprecation (Dan Carlin signature)
        assert "I'm not a historian" in BENCHMARK_PASSAGE
