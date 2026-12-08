from types import SimpleNamespace

from p_mc_optimizer.solvers.registry import run_mealpy


class FakeProblem:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.log_to = None
        self.log_file = None
        self.n_objs = 1

    def set_seed(self, seed):
        pass


class FakeTermination:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeModel:
    def __init__(self, **kwargs):
        pass

    def solve(self, **kwargs):
        self.solve_kwargs = kwargs


def run_phase(monkeypatch, phase):
    import mealpy
    import mealpy.utils.termination

    monkeypatch.setattr(mealpy, "FloatVar", lambda **kwargs: kwargs)
    monkeypatch.setattr(mealpy, "Problem", FakeProblem)
    monkeypatch.setattr(mealpy.utils.termination, "Termination", FakeTermination)

    evaluator = SimpleNamespace(
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
        evaluation_kind="objective",
        request=SimpleNamespace(phase=phase),
    )

    model = FakeModel()
    run_mealpy(evaluator, lambda **kwargs: model, {"epoch": 100}, seed=42)
    return model.solve_kwargs["termination"].kwargs


def test_pilot_does_not_enable_early_stopping(monkeypatch):
    options = run_phase(monkeypatch, "pilot")
    assert options == {"max_epoch": 100}


def test_main_enables_early_stopping(monkeypatch):
    options = run_phase(monkeypatch, "main")
    assert options == {
        "max_epoch": 100,
        "max_early_stop": 20,
        "epsilon": 1e-10,
    }
def test_real_mealpy_solver_stops_before_max_epoch():
    from mealpy.swarm_based import PSO

    class ConstantEvaluator:
        lower = [-1.0, -1.0]
        upper = [1.0, 1.0]
        evaluation_kind = "objective"
        request = SimpleNamespace(phase="main")

        def __init__(self):
            self.calls = 0

        def __call__(self, x):
            self.calls += 1
            return 1.0

    evaluator = ConstantEvaluator()

    run_mealpy(
        evaluator,
        PSO.OriginalPSO,
        {"epoch": 100, "pop_size": 20},
        seed=42,
    )

    assert evaluator.calls > 0
    assert evaluator.calls < 100 * 20