from wsrag.walk import compile_glob, rule_for


def test_project_prefix_matches_directory_and_children():
    patterns = ("adagio/experiments/**",)
    assert rule_for("adagio/experiments", patterns) == patterns[0]
    assert rule_for("adagio/experiments/run1", patterns) == patterns[0]
    assert rule_for("adagio/other", patterns) is None


def test_globstar_matches_at_any_depth():
    patterns = ("**/node_modules/**",)
    assert rule_for("node_modules", patterns) == patterns[0]
    assert rule_for("a/node_modules", patterns) == patterns[0]
    assert rule_for("a/b/node_modules/pkg", patterns) == patterns[0]
    assert rule_for("a/node_modules_extra", patterns) is None


def test_nested_globstar():
    patterns = ("rag-src/**/__pycache__/**",)
    assert rule_for("rag-src/__pycache__", patterns) == patterns[0]
    assert rule_for("rag-src/src/wsrag/__pycache__", patterns) == patterns[0]


def test_case_insensitive_on_windows_paths():
    patterns = ("**/logs/**",)
    assert rule_for("Project/Logs", patterns) == patterns[0]


def test_simple_star_does_not_cross_slash():
    assert not compile_glob("bangkok/*").match("bangkok/a/b")
    assert compile_glob("bangkok/prometheus-*/**").match("bangkok/prometheus-3.4.1/nested")


def test_bin_does_not_match_mybin():
    patterns = ("**/bin/**",)
    assert rule_for("src/bin", patterns) == patterns[0]
    assert rule_for("src/mybin", patterns) is None
