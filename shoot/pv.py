"""
Read "plan vecteur" (PV) files

A PV file is a text file that describes ocean structures, one block per
structure, as written by :meth:`shoot.eddies.eddies2d.Eddies2D.to_pv` or by
other tools. It starts with a header::

    NomPV       TOTO
    TypePV      PVT
    Nb_Tourb       2
    Nb_Front       1
    Nb_ZE          0

followed by the blocks. Each block starts with a ``Nom`` line, and is made
of ``key value`` lines and of a list of points::

    Nom                                   A00
    Reference                             0
    Date                                  2024-01-31/00:00
    Liste_Points(lon/lat)
    14.2675/33.0625
    14.2845/33.0039
    ...
    Centre(lon/lat)                       14.5582/33.3503
    Sens_de_rotation                      Anticyclonique

The reader is tolerant:

- keys and values are separated by spaces, whatever the width of the key
  column;
- a block ends at the next ``Nom`` line, and blank lines are ignored;
- the list of points ends at the first line that is not a ``lon/lat``
  pair;
- ``-`` is a missing value;
- values are kept as strings: only the fields that are used are converted,
  by the properties of :class:`PVBlock`.

The blocks are sorted by kind:

1. **front** if the name contains ``GT``, such as ``GTA05``;
2. **eddy** if the block has a rotation (``Sens_de_rotation``) and a list
   of points;
3. **other** otherwise, with a warning.
"""

import re

import numpy as np

from . import ShootError, shoot_warn

#: Keys of the header
HEADER_KEYS = ("NomPV", "TypePV", "Nb_Tourb", "Nb_Front", "Nb_ZE")

#: Key of the line that starts a block
BLOCK_KEY = "Nom"

#: Key of the line that starts the list of points
POINTS_KEY = "Liste_Points(lon/lat)"

#: Fields that an eddy block must have
EDDY_REQUIRED_KEYS = ("Date", "Centre(lon/lat)", "Sens_de_rotation", POINTS_KEY)

#: Eddy type from the rotation (``Sens_de_rotation``), in lower case
ROTATIONS = {"cyclonique": "cyclone", "anticyclonique": "anticyclone"}

#: Missing value
MISSING = "-"

_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_PAIR = re.compile(rf"^\s*({_NUMBER})\s*/\s*({_NUMBER})\s*$")


class PVError(ShootError, ValueError):
    """Error in the content of a PV file"""


def parse_pair(text):
    """Parse a ``lon/lat`` pair

    Parameters
    ----------
    text : str

    Returns
    -------
    tuple of float or None
        ``(lon, lat)``, or None if the text is not a pair.
    """
    m = _PAIR.match(text)
    if m:
        return float(m.group(1)), float(m.group(2))


def parse_date(text):
    """Parse a PV date such as ``2024-01-31/00:00``

    Parameters
    ----------
    text : str

    Returns
    -------
    numpy.datetime64

    Raises
    ------
    ValueError
        If the date cannot be read.
    """
    return np.datetime64(text.strip().replace("/", "T"), "s")


class PVBlock:
    """One block of a PV file: an eddy, a front or another structure

    Parameters
    ----------
    fields : dict
        Values of the block by key, as strings. A missing value (``-``) is None.
    points : array_like
        Points of the list ``Liste_Points(lon/lat)``, of shape ``(npts, 2)``.
    has_points : bool
        Whether the block has a ``Liste_Points(lon/lat)`` line, even with no point.
    lineno : int
        Line number of the start of the block in the file, for messages.
    """

    def __init__(self, fields, points=None, has_points=False, lineno=None):
        self.fields = fields
        self.points = np.zeros((0, 2)) if points is None else np.asarray(points, dtype="d").reshape(-1, 2)
        self.has_points = has_points
        self.lineno = lineno

    def __repr__(self):
        return f"<PVBlock {self.kind} {self.name!r}: {len(self.fields)} fields, {len(self.points)} points>"

    def __contains__(self, key):
        return key in self.fields or (key == POINTS_KEY and self.has_points)

    def get(self, key, default=None):
        """Value of a field as a string, or `default` if it is absent or missing"""
        value = self.fields.get(key)
        return default if value is None else value

    @property
    def name(self):
        """Name of the block (``Nom``)"""
        return self.get(BLOCK_KEY, "")

    @property
    def where(self):
        """Description of the block for messages"""
        where = f"block {self.name!r}"
        if self.lineno is not None:
            where += f" (line {self.lineno})"
        return where

    @property
    def kind(self):
        """Kind of the block: ``"front"``, ``"eddy"`` or ``"other"``"""
        if "GT" in self.name:
            return "front"
        if "Sens_de_rotation" in self.fields and self.has_points:
            return "eddy"
        return "other"

    @property
    def lon(self):
        """Longitudes of the points"""
        return self.points[:, 0]

    @property
    def lat(self):
        """Latitudes of the points"""
        return self.points[:, 1]

    @property
    def date(self):
        """Date (``Date``) as a :class:`numpy.datetime64`, or None if absent

        Raises
        ------
        PVError
            If the date cannot be read.
        """
        text = self.get("Date")
        if text is None:
            return
        try:
            return parse_date(text)
        except ValueError:
            raise PVError(f"Cannot read the date {text!r} of {self.where}") from None

    @property
    def center(self):
        """Center (``Centre(lon/lat)``) as ``(lon, lat)``, or None if absent

        Raises
        ------
        PVError
            If the center cannot be read.
        """
        text = self.get("Centre(lon/lat)")
        if text is None:
            return
        center = parse_pair(text)
        if center is None:
            raise PVError(f"Cannot read the center {text!r} of {self.where}")
        return center

    @property
    def eddy_type(self):
        """Eddy type from the rotation: ``"cyclone"``, ``"anticyclone"``, or None if absent

        Raises
        ------
        PVError
            If the rotation is unknown.
        """
        text = self.get("Sens_de_rotation")
        if text is None:
            return
        try:
            return ROTATIONS[text.lower()]
        except KeyError:
            raise PVError(
                f"Unknown rotation {text!r} of {self.where}: expected one of "
                + ", ".join(r.capitalize() for r in ROTATIONS)
            ) from None

    def get_float(self, key):
        """Value of a field as a float, or None if it is absent or missing

        Raises
        ------
        PVError
            If the value is not a number.
        """
        text = self.get(key)
        if text is None:
            return
        try:
            return float(text)
        except ValueError:
            raise PVError(f"Cannot read {key} = {text!r} of {self.where} as a number") from None

    def check_eddy(self):
        """Check that the block is a valid eddy

        The required fields (:data:`EDDY_REQUIRED_KEYS`) must be present and not
        missing, the date, the center and the rotation must be readable, and the
        list of points must not be empty.

        Raises
        ------
        PVError
        """
        missing = [key for key in EDDY_REQUIRED_KEYS if key != POINTS_KEY and self.get(key) is None]
        if missing:
            raise PVError(f"Missing field(s) {', '.join(missing)} in eddy {self.where}")
        if not len(self.points):
            raise PVError(f"No point in the list {POINTS_KEY} of eddy {self.where}")
        self.date
        self.center
        self.eddy_type


class PV:
    """Content of a PV file

    Parameters
    ----------
    header : dict
        Values of the header by key. The counts (``Nb_*``) are integers when
        they can be read.
    blocks : list of PVBlock
        All the blocks, in the order of the file.
    path : str, optional
        Path of the file.

    Attributes
    ----------
    eddies : list of PVBlock
        Eddy blocks.
    fronts : list of PVBlock
        Front blocks, kept for information.
    others : list of PVBlock
        Blocks that are neither eddies nor fronts.
    """

    def __init__(self, header, blocks, path=None):
        self.header = header
        self.blocks = blocks
        self.path = path
        self.eddies = [block for block in blocks if block.kind == "eddy"]
        self.fronts = [block for block in blocks if block.kind == "front"]
        self.others = [block for block in blocks if block.kind == "other"]

    def __repr__(self):
        return (
            f"<PV {self.name!r}: {len(self.eddies)} eddies, {len(self.fronts)} fronts, "
            f"{len(self.others)} others>"
        )

    @property
    def name(self):
        """Name of the PV (``NomPV``)"""
        return self.header.get("NomPV")

    @property
    def dates(self):
        """Sorted unique dates of the eddies, or of the fronts if there is no eddy"""
        blocks = self.eddies or self.fronts
        dates = [block.date for block in blocks]
        return np.unique([date for date in dates if date is not None]).astype("M8[s]")

    def check(self):
        """Check the eddies and the counts of the header

        Raises
        ------
        PVError
            If an eddy block is not valid (:meth:`PVBlock.check_eddy`).

        Warns
        -----
        ShootWarning
            If the counts of the header do not match the blocks, or for blocks
            that are neither eddies nor fronts.
        """
        for block in self.eddies:
            block.check_eddy()
        for block in self.others:
            shoot_warn(f"Ignoring {block.where} of {self._where}: neither an eddy nor a front", stacklevel=3)
        nb_eddies = self.header.get("Nb_Tourb")
        if isinstance(nb_eddies, int) and nb_eddies != len(self.eddies):
            shoot_warn(
                f"{self._where} has {len(self.eddies)} eddy blocks but Nb_Tourb = {nb_eddies}", stacklevel=3
            )
        counts = [self.header.get(key) for key in ("Nb_Front", "Nb_ZE")]
        if all(isinstance(count, int) for count in counts):
            nb_others = len(self.fronts) + len(self.others)
            if sum(counts) != nb_others:
                shoot_warn(
                    f"{self._where} has {nb_others} front or other blocks but "
                    f"Nb_Front + Nb_ZE = {sum(counts)}",
                    stacklevel=3,
                )

    @property
    def _where(self):
        return "PV file " + (repr(str(self.path)) if self.path is not None else repr(self.name))


def _read_lines(path):
    """Read the lines of a text file in UTF-8, or Latin-1 if it is not UTF-8

    Raises
    ------
    PVError
        If the file is binary, such as a netcdf file.
    """
    with open(path, "rb") as f:
        content = f.read()
    if b"\x00" in content:
        raise PVError(f"{str(path)!r} is not a PV file: it is a binary file")
    try:
        return content.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        return content.decode("latin-1").splitlines()


def _split_line(line):
    """Split a line into a key and a value, None if missing"""
    parts = line.strip().split(None, 1)
    key = parts[0]
    value = parts[1].strip() if len(parts) > 1 else None
    if value == MISSING:
        value = None
    return key, value


def parse_pv(lines, path=None):
    """Parse the lines of a PV file

    Parameters
    ----------
    lines : list of str
        Lines of the file.
    path : str, optional
        Path of the file, for messages.

    Returns
    -------
    PV
        Not checked: see :meth:`PV.check`.
    """
    header = {}
    blocks = []
    block = None
    in_points = False
    points = []

    def warn_duplicate(key, where, lineno):
        shoot_warn(f"Duplicate key {key!r} in {where} (line {lineno}): keeping the first value", stacklevel=4)

    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue

        # Points
        if in_points:
            point = parse_pair(line)
            if point is not None:
                points.append(point)
                continue
            block.points = np.asarray(points, dtype="d").reshape(-1, 2)
            in_points = False

        key, value = _split_line(line)

        # New block
        if key == BLOCK_KEY:
            block = PVBlock({}, lineno=lineno)
            blocks.append(block)

        # Header
        if block is None:
            if key in header:
                warn_duplicate(key, "the header", lineno)
                continue
            if key.startswith("Nb_") and value is not None:
                try:
                    value = int(value)
                except ValueError:
                    pass
            header[key] = value
            continue

        # Start of the points
        if key == POINTS_KEY:
            if block.has_points:
                warn_duplicate(key, block.where, lineno)
            block.has_points = True
            in_points = True
            points = []
            continue

        # Field
        if key in block.fields:
            warn_duplicate(key, block.where, lineno)
            continue
        block.fields[key] = value

    if in_points:
        block.points = np.asarray(points, dtype="d").reshape(-1, 2)

    return PV(header, blocks, path=path)


def read_pv(path, check=True):
    """Read a PV file

    Parameters
    ----------
    path : str
        Path of the file.
    check : bool, default True
        Check the eddies and the counts of the header with :meth:`PV.check`.

    Returns
    -------
    PV

    Raises
    ------
    PVError
        If `check` is True and an eddy block is not valid.

    Examples
    --------
    .. code-block:: python

        from shoot.pv import read_pv

        pv = read_pv("structures.pv")
        for block in pv.eddies:
            print(block.name, block.date, block.eddy_type, block.center, len(block.points))
    """
    pv = parse_pv(_read_lines(path), path=path)
    if check:
        pv.check()
    return pv
