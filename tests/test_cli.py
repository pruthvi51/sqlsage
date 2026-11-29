from click.testing import CliRunner

from sqlsage.cli import cli


def test_cli_translate():
    res = CliRunner().invoke(cli, ["translate", "count all patients"])
    assert res.exit_code == 0
    assert "Generated SQL" in res.output
    assert "VERIFIED [OK]" in res.output


def test_cli_bench():
    res = CliRunner().invoke(cli, ["bench"])
    assert res.exit_code == 0
    assert "SyntaxValid=100.0%" in res.output
    assert "Hallucination=0.0%" in res.output


def test_cli_status():
    res = CliRunner().invoke(cli, ["status"])
    assert res.exit_code == 0
    assert "SQLSage" in res.output
    assert "CareLake-QA" in res.output


def test_cli_graph_valid():
    res = CliRunner().invoke(cli, ["graph", "--tables", "encounters,conditions"])
    assert res.exit_code == 0
    assert "patients" in res.output
    assert "Steiner Tree Subgraph" in res.output


def test_cli_graph_unknown_table_exits_nonzero():
    res = CliRunner().invoke(cli, ["graph", "--tables", "encounters,nonexistent_xyz"])
    assert res.exit_code != 0
