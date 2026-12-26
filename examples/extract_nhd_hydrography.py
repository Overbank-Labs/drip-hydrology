#!/usr/bin/env python3
# Copyright 2026 Overbank Labs LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Extract exact NHDPlus hydrography (catchment polygons and flowlines) via the EPA/USGS NHDPlus REST API.

No manual guessing: queries official federal hydrography geometries for Paint Rock River (USGS 03574500).
"""

import json
import urllib.parse
import urllib.request

BASE_URL = "https://watersgeo.epa.gov/arcgis/rest/services/NHDPlus/NHDPlus/MapServer"


def extract_huc12_subwatersheds() -> dict:
    """Fetch exact official HUC-12 subwatershed boundary polygons as GeoJSON."""
    print("Fetching exact HUC-12 subwatershed polygons from EPA NHDPlus REST API...")
    # Paint Rock River sub-watersheds in HUC-8 06030002
    huc_prefix = "0603000201%"
    where_clause = f"huc_12 LIKE '{huc_prefix}' OR huc_12 IN ('060300020201', '060300020202', '060300020203')"
    params = {
        "where": where_clause,
        "outFields": "huc_12,hu_12_name,area_sqkm",
        "f": "geojson",
        "outSR": "4326",
    }
    url = f"{BASE_URL}/7/query?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "drip-hydrography-extractor"})
    with urllib.request.urlopen(req) as resp:
        geojson = json.loads(resp.read().decode("utf-8"))
    print(f"  Retrieved {len(geojson.get('features', []))} subwatershed polygons.")
    return geojson


def extract_stream_flowlines() -> dict:
    """Fetch exact NHDPlus network stream flowlines for Paint Rock River and major tributaries."""
    print("Fetching exact stream flowlines from EPA NHDPlus REST API...")
    names = "'Paint Rock River', 'Larkin Fork', 'Estill Fork', 'Hurricane Creek', 'Guess Creek', 'Lick Fork'"
    where_clause = f"gnis_name IN ({names}) AND reachcode LIKE '06030002%'"
    params = {
        "where": where_clause,
        "outFields": "gnis_name,lengthkm,slope,comid,fromnode,tonode,reachcode,streamorder",
        "f": "geojson",
        "outSR": "4326",
    }
    url = f"{BASE_URL}/2/query?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "drip-hydrography-extractor"})
    with urllib.request.urlopen(req) as resp:
        geojson = json.loads(resp.read().decode("utf-8"))
    print(f"  Retrieved {len(geojson.get('features', []))} stream reach segments.")
    return geojson


def main():
    subbasins_geojson = extract_huc12_subwatersheds()
    flowlines_geojson = extract_stream_flowlines()

    # Save to examples
    sub_path = "examples/paint_rock_nhd_subbasins.geojson"
    flow_path = "examples/paint_rock_nhd_flowlines.geojson"

    with open(sub_path, "w") as f:
        json.dump(subbasins_geojson, f, indent=2)
    print(f"Saved subwatershed polygons to: {sub_path}")

    with open(flow_path, "w") as f:
        json.dump(flowlines_geojson, f, indent=2)
    print(f"Saved stream flowlines to: {flow_path}")

    # Print summary
    print("\nExact Hydrography Extracted from NHDPlus:")
    for feat in subbasins_geojson["features"]:
        props = feat["properties"]
        print(f"  • HUC-12 {props['huc_12']}: {props['hu_12_name']:30s} ({props['area_sqkm']:.1f} km²)")


if __name__ == "__main__":
    main()
