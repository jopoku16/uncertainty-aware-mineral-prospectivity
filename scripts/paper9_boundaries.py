"""Official boundary masks from Natural Earth 10m admin-1 states and provinces (public domain),
file data/raw/boundaries_naturalearth/ne_10m_admin_1_states_provinces.zip (downloaded 2026-11-26 from naciscdn.org).
Minimal shapefile and dBase readers (standard library and numpy only). Run this file to extract the rings once
into data/processed/boundary_rings.json; other scripts call us_land() and bc_province()."""
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
ZIP = PROJECT / "data" / "raw" / "boundaries_naturalearth" / "ne_10m_admin_1_states_provinces.zip"
RINGS = PROJECT / "data" / "processed" / "boundary_rings.json"
WEST_BOX = (-126.0, 30.0, -107.0, 44.5)  # lon min, lat min, lon max, lat max


def read_dbf(raw):
    n, hlen, rlen = struct.unpack("<IHH", raw[4:12])
    fields, pos = [], 32
    while raw[pos] != 0x0D:
        name = raw[pos:pos + 11].split(b"\x00")[0].decode("ascii")
        fields.append((name, raw[pos + 16]))
        pos += 32
    recs = []
    for i in range(n):
        rec = raw[hlen + i * rlen: hlen + (i + 1) * rlen]
        off, d = 1, {}
        for name, ln in fields:
            d[name] = rec[off:off + ln].decode("utf-8", errors="replace").replace(chr(0), " ").strip()
            off += ln
        recs.append(d)
    return recs


def read_shp(raw):
    shapes, pos = [], 100
    while pos < len(raw):
        _, clen = struct.unpack(">ii", raw[pos:pos + 8])
        body = raw[pos + 8: pos + 8 + 2 * clen]
        pos += 8 + 2 * clen
        st = struct.unpack("<i", body[:4])[0]
        if st not in (5, 15, 25):
            shapes.append([])
            continue
        nparts, npts = struct.unpack("<ii", body[36:44])
        parts = list(struct.unpack("<%di" % nparts, body[44:44 + 4 * nparts])) + [npts]
        pts = np.frombuffer(body[44 + 4 * nparts: 44 + 4 * nparts + 16 * npts], dtype="<f8").reshape(-1, 2)
        shapes.append([pts[parts[k]:parts[k + 1]].copy() for k in range(nparts)])
    return shapes


def extract():
    with zipfile.ZipFile(ZIP) as z:
        base = [n for n in z.namelist() if n.endswith(".shp")][0][:-4]
        recs = read_dbf(z.read(base + ".dbf"))
        shapes = read_shp(z.read(base + ".shp"))
    assert len(recs) == len(shapes), (len(recs), len(shapes))
    out = {"source": "Natural Earth 10m admin_1_states_provinces", "us": {}, "bc": []}
    for rec, rings in zip(recs, shapes):
        name = rec.get("name", "")
        if rec.get("adm0_a3") == "USA":
            keep = [r for r in rings if r[:, 0].max() >= WEST_BOX[0] and r[:, 0].min() <= WEST_BOX[2] and r[:, 1].max() >= WEST_BOX[1] and r[:, 1].min() <= WEST_BOX[3]]
            if keep:
                out["us"][name] = [np.round(r, 4).tolist() for r in keep]
        if rec.get("adm0_a3") == "CAN" and name == "British Columbia":
            out["bc"] = [np.round(r, 4).tolist() for r in rings]
    RINGS.write_text(json.dumps(out))
    print("US states in the western box:", sorted(out["us"]))
    print("British Columbia rings:", len(out["bc"]), "vertices:", sum(len(r) for r in out["bc"]))
    return out


def _inside(lat, lon, rings):
    x, y = np.asarray(lon, float), np.asarray(lat, float)
    res = np.zeros(len(x), bool)
    for r in rings:
        r = np.asarray(r, float)
        if x.max() < r[:, 0].min() or x.min() > r[:, 0].max() or y.max() < r[:, 1].min() or y.min() > r[:, 1].max():
            continue
        x1, y1, x2, y2 = r[:-1, 0], r[:-1, 1], r[1:, 0], r[1:, 1]
        for s in range(0, len(x), 2000):
            xs, ys = x[s:s + 2000, None], y[s:s + 2000, None]
            cond = (y1[None, :] > ys) != (y2[None, :] > ys)
            xi = (x2 - x1)[None, :] * (ys - y1[None, :]) / (y2 - y1 + 1e-300)[None, :] + x1[None, :]
            res[s:s + 2000] ^= (np.sum(cond & (xs < xi), axis=1) % 2).astype(bool)
    return res


def _load():
    return json.loads(RINGS.read_text()) if RINGS.exists() else extract()


def us_land(lat, lon):
    d = _load()
    return _inside(lat, lon, [r for rings in d["us"].values() for r in rings])


def us_state(lat, lon, name):
    return _inside(lat, lon, _load()["us"][name])


def bc_province(lat, lon):
    return _inside(lat, lon, _load()["bc"])


if __name__ == "__main__":
    extract()
    t = np.array([[39.5, -119.8], [36.17, -115.14], [34.05, -118.24], [40.76, -111.89], [33.45, -112.07], [32.0, -115.0], [37.0, -124.0],
                  [49.28, -123.12], [54.0, -125.0], [58.3, -134.4], [53.5, -113.5], [48.4, -123.4], [53.25, -132.0], [52.0, -130.0]])
    names = ["Reno", "Las Vegas", "Los Angeles", "Salt Lake City", "Phoenix", "Mexico (Baja)", "Pacific", "Vancouver", "central BC", "Juneau AK",
             "Edmonton AB", "Victoria", "Haida Gwaii", "Hecate Strait/ocean"]
    for nm, a, c in zip(names, us_land(t[:, 0], t[:, 1]), bc_province(t[:, 0], t[:, 1])):
        print(f"{nm:22s} US land {bool(a)}  BC {bool(c)}")
