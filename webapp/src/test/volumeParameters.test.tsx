/** Run viewer: a selected output lists only the parameters that produced it. */
import React from "react";
import { render, screen } from "@testing-library/react";
import { describe, it, expect } from "vitest";
import MetadataPanel from "../components/MetadataPanel";
import { parametersForVolume } from "../components/volumeParameters";
import type { ManifestEntry, VolumeInfo } from "../types/manifest";

const vol = (o: Partial<VolumeInfo>): VolumeInfo => ({
  name: "v", store_path: "seismic/v.zarr", variable: "amplitude", group: "Seismic", shape: [10, 10, 20],
  dtype: "float32", dims: ["inline", "crossline", "time"], chunks: [], compressor: "", attrs: {}, ...o,
});

const ENTRY: ManifestEntry = {
  run_id: "r", folder: "seismic__0101_0000_r", datestamp: "0101_0000", cube_shape: [10, 10, 20], volumes: [],
  seed: 42,
  config: {
    thickness_min: 2, thickness_max: 12, bandwidth_low: [3, 6], bandwidth_high: [20, 35], bandwidth_ord: 4,
    incident_angles: [7, 15, 24], signal_to_noise_ratio_db: [7.5, 12.5, 17.5], closure_types: ["simple"],
    angle_gathers: { enabled: true, angle_min: 5, angle_max: 45, angle_step: 2 },
  },
  parameters: { sn_db: "12.1", bandpass_bandlimit_low: "4.2", number_faults: "3", closure_voxel_pct: "0.5", angle_gather_angles: "[5.0, 7.0]" },
};

const STACK = vol({ store_path: "seismic/seismicCubes_RFC__15_degrees_0101_0000.zarr", attrs: { angle_deg: 15 } });
const GATHER = vol({ store_path: "seismic/angle_gather_0101_0000.zarr", shape: [21, 10, 10, 20], dims: ["angle", "inline", "crossline", "time"] });
const GEOLOGY = vol({ store_path: "geology/geologic_age.zarr", group: "Geology" });

describe("parametersForVolume", () => {
  it("angle stack: filter, noise and angles, not geology inputs", () => {
    const p = parametersForVolume(ENTRY, STACK)!;
    const keys = p.inputs.map(([k]) => k);
    expect(keys).toEqual(expect.arrayContaining(["incident_angles", "bandwidth_low", "signal_to_noise_ratio_db", "seed"]));
    expect(keys).not.toContain("thickness_min");
    expect(Object.fromEntries(p.realised)).toEqual({ sn_db: "12.1", bandpass_bandlimit_low: "4.2" });
  });

  it("gather and geology volumes get their own inputs", () => {
    expect(parametersForVolume(ENTRY, GATHER)!.inputs.map(([k]) => k)).toContain("angle_gathers");
    const geo = parametersForVolume(ENTRY, GEOLOGY)!;
    expect(geo.inputs.map(([k]) => k)).toEqual(["thickness_min", "thickness_max", "seed"]);
    expect(geo.realised).toEqual([["number_faults", "3"]]);
  });
});

describe("MetadataPanel parameters for a selected volume", () => {
  it("shows only the used parameters", () => {
    render(<MetadataPanel entry={ENTRY} selectedVolume={STACK} />);
    expect(screen.getByText(/Angle stacks \(post-stack\)/)).toBeInTheDocument();
    expect(screen.getByText("bandwidth_low")).toBeInTheDocument();
    expect(screen.getByText("12.1")).toBeInTheDocument();
    expect(screen.queryByText("thickness_min")).toBeNull();
    expect(screen.queryByText("number_faults")).toBeNull();
  });
});
