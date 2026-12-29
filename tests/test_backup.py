"""scripts/backup-db.sh, run for real against fake `docker` and `findmnt` programs.

No Docker and no database: the fakes come first on PATH, and tmp_path is the backup disk.
"""

import os
import stat
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "backup-db.sh"

# A "dump" is complete when it ends with END, so a cut-off one can be told apart.
FAKE_DOCKER = """
import os, sys

args = sys.argv[1:]
assert args.pop(0) == "exec"
if args[0] == "-i":
    args.pop(0)
assert args.pop(0) == "postgres"
program = args.pop(0)
names = lambda key: os.environ.get(key, "").split()

if program == "psql":
    sql = args[-1]
    assert "datallowconn AND NOT datistemplate AND datname <> 'postgres'" in sql
    if os.environ.get("FAKE_PSQL_FAILS"):
        sys.exit(2)
    print("\\n".join(names("FAKE_DBS")))
elif program == "pg_dump":
    assert "-Fc" in args
    db = args[-1]
    if db in names("FAKE_DUMP_FAILS"):
        print("half a dump")
        sys.exit(1)
    print("data of " + db)
    if db not in names("FAKE_DUMP_CUT"):
        print("END")
elif program == "pg_dumpall":
    assert "--globals-only" in args
    print("CREATE ROLE fpl;")
    if not os.environ.get("FAKE_GLOBALS_CUT"):
        print("-- PostgreSQL database cluster dump complete")
elif program == "pg_restore":
    # --list only reads the table of contents, so it must never be the check.
    if "--list" in args or "-l" in args or "--file=/dev/null" not in args:
        sys.exit("fake docker: not a full read of the dump")
    sys.exit(0 if sys.stdin.read().endswith("END\\n") else 1)
else:
    sys.exit("fake docker: unexpected " + program)
"""

FAKE_FINDMNT = """
import os, sys

assert sys.argv[1:5] == ["-n", "-o", "TARGET", "--target"]
is_raw = sys.argv[5] == os.environ["REAL_FPL_RAW_DIR"]
mount = os.environ.get("FAKE_RAW_MOUNT", "/home") if is_raw else os.environ.get("FAKE_MOUNT", "/backup")
if not mount:
    sys.exit(1)
print(mount)
"""


def age(path: Path, minutes: int = 60) -> None:
    then = time.time() - minutes * 60
    os.utime(path, (then, then))


class Setup:
    def __init__(self, tmp_path: Path):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        for name, code in (("docker", FAKE_DOCKER), ("findmnt", FAKE_FINDMNT)):
            program = bin_dir / name
            program.write_text(f"#!{sys.executable}\n{code}")
            program.chmod(0o755)
        self.disk = tmp_path / "disk"
        self.disk.mkdir()
        self.raw = tmp_path / "raw"
        self.add_raw("fpl/bootstrap/one.json.gz", "one")
        self.add_raw("fpl/element/two.json.gz", "two")
        self.env = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "REAL_FPL_BACKUP_DIR": str(self.disk),
            "REAL_FPL_RAW_DIR": str(self.raw),
            "FAKE_DBS": "fpl other",
        }

    def add_raw(self, rel: str, text: str) -> Path:
        path = self.raw / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        age(path)
        return path

    def run(self, **env: str) -> subprocess.CompletedProcess:
        # /bin/bash on purpose: on a Mac that is 3.2, the oldest the script has to work on.
        return subprocess.run(
            ["/bin/bash", str(SCRIPT)], env=self.env | env, capture_output=True, text=True
        )

    def files(self, sub: str = "") -> list[str]:
        root = self.disk / sub
        return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())

    def old_dumps(self, db: str, count: int) -> list[str]:
        folder = self.disk / "postgres" / db
        folder.mkdir(parents=True, exist_ok=True)
        names = [f"{db}-{date(2000, 1, 1) + timedelta(days=i)}.dump" for i in range(count)]
        for name in names:
            (folder / name).write_text("old")
        return names


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


def today_files() -> list[str]:
    day = date.today()
    return [
        f"postgres/_globals/globals-{day}.sql",
        f"postgres/fpl/fpl-{day}.dump",
        f"postgres/other/other-{day}.dump",
    ]


def test_writes_every_database_the_globals_and_the_raw_files_privately(setup):
    result = setup.run()
    assert result.returncode == 0, result.stderr
    assert setup.files("postgres") == [f.removeprefix("postgres/") for f in today_files()]
    assert setup.files("real_fpl/raw") == ["fpl/bootstrap/one.json.gz", "fpl/element/two.json.gz"]
    for path in setup.disk.rglob("*"):
        assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600), path
    # One line per item, for the journal.
    assert len(result.stdout.splitlines()) == 4


def test_a_new_database_needs_no_other_change(setup):
    result = setup.run(FAKE_DBS="fpl other brand_new")
    assert result.returncode == 0, result.stderr
    assert len(setup.files("postgres/brand_new")) == 1


@pytest.mark.parametrize(
    "env",
    [{"FAKE_MOUNT": "/"}, {"FAKE_MOUNT": ""}, {"FAKE_MOUNT": "/home"}, {"FAKE_RAW_MOUNT": ""}],
    ids=["main disk", "findmnt fails", "same disk as raw", "raw disk unknown"],
)
def test_refuses_a_disk_that_is_not_a_separate_mount(setup, env):
    result = setup.run(**env)
    assert result.returncode != 0
    assert result.stderr
    assert list(setup.disk.iterdir()) == []


def test_refuses_a_backup_folder_that_does_not_exist(setup, tmp_path):
    missing = tmp_path / "nowhere"
    assert setup.run(REAL_FPL_BACKUP_DIR=str(missing)).returncode != 0
    assert not missing.exists()


@pytest.mark.parametrize("fault", ["FAKE_DUMP_FAILS", "FAKE_DUMP_CUT"])
def test_a_bad_dump_keeps_the_old_files_and_the_rest_is_still_saved(setup, fault):
    old = setup.old_dumps("fpl", 30)
    result = setup.run(**{fault: "fpl"})
    assert result.returncode == 1
    assert "database fpl" in result.stderr
    # Nothing new, nothing pruned, no .partial left.
    assert setup.files("postgres/fpl") == old
    assert len(setup.files("postgres/other")) == 1
    assert len(setup.files("postgres/_globals")) == 1
    assert len(setup.files("real_fpl/raw")) == 2


def test_incomplete_globals_are_not_kept(setup):
    result = setup.run(FAKE_GLOBALS_CUT="1")
    assert result.returncode == 1
    assert "globals" in result.stderr
    assert setup.files("postgres/_globals") == []
    assert len(setup.files("postgres/fpl")) == 1


@pytest.mark.parametrize("env", [{"FAKE_PSQL_FAILS": "1"}, {"FAKE_DBS": ""}])
def test_no_database_list_is_a_failure(setup, env):
    result = setup.run(**env)
    assert result.returncode == 1
    assert "databases" in result.stderr
    assert len(setup.files("postgres/_globals")) == 1
    assert len(setup.files("real_fpl/raw")) == 2


def test_the_31st_dump_removes_only_the_oldest(setup):
    old = setup.old_dumps("fpl", 30)
    unrelated = ["fpl-before-upgrade.dump", "fpl-1999-01-01.dump.bak"]
    for name in unrelated:
        (setup.disk / "postgres" / "fpl" / name).write_text("mine")
    result = setup.run()
    assert result.returncode == 0, result.stderr
    expected = old[1:] + [f"fpl-{date.today()}.dump"] + unrelated
    assert setup.files("postgres/fpl") == sorted(expected)


def test_a_second_run_on_one_day_replaces_the_file(setup):
    assert setup.run().returncode == 0
    leftover = setup.disk / "postgres" / "fpl" / ".partial"
    leftover.write_text("from a killed run")
    assert setup.run().returncode == 0
    assert setup.files("postgres") == [f.removeprefix("postgres/") for f in today_files()]


def test_raw_copy_only_adds(setup):
    assert setup.run().returncode == 0
    copy = setup.disk / "real_fpl" / "raw"
    setup.add_raw("fpl/bootstrap/one.json.gz", "changed")
    (setup.raw / "fpl/element/two.json.gz").unlink()
    setup.add_raw("fpl/element/three.json.gz", "three")
    fresh = setup.add_raw("fpl/element/fresh.json.gz", "half writ")
    age(fresh, minutes=1)

    result = setup.run()
    assert result.returncode == 0, result.stderr
    assert "1 new files" in result.stdout
    assert (copy / "fpl/bootstrap/one.json.gz").read_text() == "one"
    assert (copy / "fpl/element/two.json.gz").read_text() == "two"
    assert (copy / "fpl/element/three.json.gz").read_text() == "three"
    assert not (copy / "fpl/element/fresh.json.gz").exists()

    age(fresh)
    assert setup.run().returncode == 0
    assert (copy / "fpl/element/fresh.json.gz").read_text() == "half writ"


@pytest.mark.parametrize("create", [False, True], ids=["missing", "empty"])
def test_no_raw_files_fails_but_the_databases_are_saved(setup, tmp_path, create):
    folder = tmp_path / "wrong_path"
    if create:
        folder.mkdir()
    result = setup.run(REAL_FPL_RAW_DIR=str(folder))
    assert result.returncode == 1
    assert "raw" in result.stderr
    assert setup.files("postgres") == [f.removeprefix("postgres/") for f in today_files()]
