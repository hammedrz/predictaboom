"""Package the game for the system this runs on: a .deb on Linux, a zip and an installer on Windows.

    uv run --group build python packaging/build.py
"""
import os
import re
import shutil
import struct
import subprocess
import sys
import tomllib
from importlib.metadata import distributions
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"  # drawing the icon needs no window

import pygame  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BUILD, DIST = ROOT / "build", ROOT / "dist"
APP = BUILD / "app" / "predictaboom"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
ABOUT = "Dodge game against a network that learns your habits"
# The hand tracker and what it brings along would add hundreds of MB.
LEAVE_OUT = ("mediapipe", "cv2", "matplotlib", "PIL", "tkinter", "pytest", "PyInstaller")


def icon(size):
    from outrun.view import GHOST, INK, disc
    s = pygame.Surface((256, 256), pygame.SRCALPHA)
    s.blit(disc(80, GHOST, 16), (80, 40))
    s.blit(disc(68, INK), (16, 68))
    path = BUILD / f"icon-{size}.png"
    pygame.image.save(pygame.transform.smoothscale(s, (size, size)), path)
    return path


def ico():
    """An .ico file is a small table followed by ordinary PNG pictures."""
    sizes = (16, 32, 48, 256)
    pictures = [icon(n).read_bytes() for n in sizes]
    head, at = struct.pack("<3H", 0, 1, len(sizes)), 6 + 16 * len(sizes)
    for n, p in zip(sizes, pictures):
        head += struct.pack("<4B2H2I", n % 256, n % 256, 0, 0, 1, 32, len(p), at)
        at += len(p)
    path = BUILD / "icon.ico"
    path.write_bytes(head + b"".join(pictures))
    return path


def licenses(folder):
    """The licences of the libraries inside the package have to travel with it."""
    for d in distributions():
        for f in d.files or ():
            legal = ".dist-info" in str(f) and re.match(r"(licen[sc]e|copying|notice|authors)", f.name, re.I)
            if legal or f.name == "LGPL.txt":  # the second is pygame's
                source = Path(d.locate_file(f))
                if source.is_file():
                    to = folder / d.metadata["Name"]
                    to.mkdir(parents=True, exist_ok=True)
                    shutil.copy(source, to / f.name)
    for source in (Path(sys.base_prefix) / "LICENSE.txt", Path(os.__file__).parent / "LICENSE.txt"):
        if source.is_file():
            shutil.copy(source, folder / "Python.txt")


def slim():
    """PyTorch brings its own test programs and build tools: about 170 MB the game never opens."""
    torch = APP / "_internal" / "torch"
    shutil.rmtree(torch / "test", ignore_errors=True)
    for f in [*torch.glob("bin/test_*"), *torch.glob("bin/protoc*"), *torch.glob("lib/*.lib")]:
        f.unlink()


def freeze():
    args = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--name", "predictaboom", "--windowed",
            "--distpath", APP.parent, "--workpath", BUILD / "work", "--specpath", BUILD, "--paths", ROOT,
            "--icon", ico(), "--add-data", f"{ROOT / 'outrun' / 'fonts'}{os.pathsep}outrun/fonts"]
    for name in LEAVE_OUT:
        args += ["--exclude-module", name]
    subprocess.run([*map(str, args), str(ROOT / "packaging" / "launch.py")], check=True, cwd=ROOT)
    slim()
    licenses(APP / "licenses")


def deb():
    # The system's own C++ library must win: graphics drivers may need a newer one than ours.
    for f in [*APP.rglob("libstdc++.so*"), *APP.rglob("libgcc_s.so*")]:
        f.unlink()
    tree = BUILD / "deb"
    shutil.rmtree(tree, ignore_errors=True)
    shutil.copytree(APP, tree / "opt" / "predictaboom", symlinks=True)
    for folder in ("DEBIAN", "usr/bin", "usr/share/applications", "usr/share/icons/hicolor/256x256/apps",
                   "usr/share/doc/predictaboom"):
        (tree / folder).mkdir(parents=True)
    (tree / "usr/bin/predictaboom").symlink_to("/opt/predictaboom/predictaboom")
    shutil.copy(icon(256), tree / "usr/share/icons/hicolor/256x256/apps/predictaboom.png")
    (tree / "usr/share/applications/predictaboom.desktop").write_text(
        f"[Desktop Entry]\nType=Application\nName=Predictaboom\nComment={ABOUT}\n"
        "Exec=predictaboom\nIcon=predictaboom\nCategories=Game;ArcadeGame;\n")
    (tree / "usr/share/doc/predictaboom/copyright").write_text(
        "Source: https://github.com/hammedrz/predictaboom\n"
        "The licences of the bundled libraries are in /opt/predictaboom/licenses.\n")
    size = sum(f.stat().st_size for f in tree.rglob("*") if f.is_file() and not f.is_symlink()) // 1024
    glibc = os.confstr("CS_GNU_LIBC_VERSION").split()[1]  # it runs on this version or newer
    (tree / "DEBIAN/control").write_text(
        f"Package: predictaboom\nVersion: {VERSION}\nArchitecture: amd64\nSection: games\nPriority: optional\n"
        "Maintainer: hammedrz <290367243+hammedrz@users.noreply.github.com>\n"
        f"Installed-Size: {size}\nDepends: libc6 (>= {glibc}), libstdc++6, libgcc-s1\n"
        "Recommends: libgl1, libx11-6, libxext6, libxcursor1, libxi6, libxrandr2\n"
        f"Homepage: https://github.com/hammedrz/predictaboom\nDescription: {ABOUT}\n"
        " The enemy is a small neural network that trains on your moves while you play\n"
        " and hides mines where it thinks you are about to be.\n")
    subprocess.run(["chmod", "-R", "u=rwX,go=rX", tree], check=True)
    subprocess.run(["dpkg-deb", "--root-owner-group", "-Zxz", "--build", tree,
                    DIST / f"predictaboom_{VERSION}_amd64.deb"], check=True)


def windows():
    shutil.make_archive(str(DIST / f"Predictaboom-{VERSION}-windows-portable"), "zip", APP.parent, APP.name)
    iscc = shutil.which("iscc") or Path(os.environ["ProgramFiles(x86)"]) / "Inno Setup 6" / "ISCC.exe"
    subprocess.run([str(iscc), f"/DVersion={VERSION}", str(ROOT / "packaging" / "windows.iss")], check=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    BUILD.mkdir(exist_ok=True)
    DIST.mkdir(exist_ok=True)
    freeze()
    windows() if sys.platform == "win32" else deb()
