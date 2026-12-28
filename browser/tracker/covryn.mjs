// JavaScript wrapper for the Covryn WebAssembly tracker.
// Existing callers can keep using update/reset on the raw exports.
// New callers can load this module to select a profile and read predictions.

export const PROFILES = {
  video: 0,
  shared_motion: 1,
  dense: 2,
  unscored: 3,
  legacy: 4,
};

const CONFIG_LEN = 16;
const DET_STRIDE = 8;
const PRED_STRIDE = 8;
const CAPACITY = 256;

function writeConfig(core, options = {}) {
  const row = new Float64Array(core.memory.buffer, core.config_ptr(), CONFIG_LEN);
  row.fill(NaN);
  const profile = options.profile ?? "video";
  if (!(profile in PROFILES)) throw Error(`Unknown tracker profile: ${profile}`);
  row[0] = PROFILES[profile];
  if (options.width != null) row[1] = options.width;
  if (options.height != null) row[2] = options.height;
  if (options.fps != null) row[3] = options.fps;
  if (options.maxAgeS != null) row[4] = options.maxAgeS;
  if (options.maxLostAgeS != null) row[5] = options.maxLostAgeS;
  if (options.lowConfidenceThreshold != null) row[6] = options.lowConfidenceThreshold;
  if (options.highConfidenceThreshold != null) row[7] = options.highConfidenceThreshold;
  if (options.newTrackThreshold != null) row[8] = options.newTrackThreshold;
  if (options.minReactivationIou != null) row[9] = options.minReactivationIou;
  if (options.minHits != null) row[10] = options.minHits;
  if (options.highMinIou != null) row[11] = options.highMinIou;
  if (options.lowMinIou != null) row[12] = options.lowMinIou;
  if (options.predictions != null) row[13] = options.predictions ? 1 : 0;
  if (options.maxMahalanobisSquared != null) row[14] = options.maxMahalanobisSquared;
  if (options.measurementVariance != null) row[15] = options.measurementVariance;
}

export function configureTracker(core, options = {}) {
  writeConfig(core, options);
  if (core.configure() < 0) throw Error("Tracker rejected this configuration.");
  return core;
}

export function setPredictions(core, enabled) {
  if (core.set_predictions(enabled ? 1 : 0) < 0) {
    throw Error("Tracker rejected the predictions flag.");
  }
}

export function readPredictions(core) {
  const count = core.predictions_count();
  const view = new Float64Array(core.memory.buffer, core.predictions_ptr(), count * PRED_STRIDE);
  return Array.from({ length: count }, (_, i) => {
    const o = i * PRED_STRIDE;
    return {
      track_id: view[o],
      bbox: [view[o + 1], view[o + 2], view[o + 3], view[o + 4]],
      confirmed: Boolean(view[o + 5]),
      predicted: true,
      age_s: view[o + 6],
      frames_since_seen: view[o + 7],
    };
  });
}

export function updateTracker(core, time, rows, { appearance = false } = {}) {
  if (rows.length > CAPACITY) throw Error("Tracker capacity is 256 boxes.");
  const view = () => new Float64Array(core.memory.buffer, core.buffer_ptr(), rows.length * DET_STRIDE);
  const inputs = view();
  rows.forEach((row, i) => {
    const bbox = row.bbox ?? row;
    const score = row.confidence ?? row.score ?? 1;
    const classId = row.class_id ?? row.classId ?? -1;
    let packed = -1;
    if (appearance) {
      const rgb = row.appearance_rgb ?? row.rgb;
      packed = rgb ? (rgb[0] << 16) | (rgb[1] << 8) | rgb[2] : -1;
    }
    inputs.set([bbox[0], bbox[1], bbox[2], bbox[3], score, classId, packed, 0], DET_STRIDE * i);
  });
  const update = appearance ? core.update_with_appearance : core.update;
  const assigned = update(time, rows.length);
  if (assigned < 0) throw Error("Tracker rejected this frame. Restart the stream.");
  const out = view();
  const associations = rows.map((_, i) => ({
    detection_index: i,
    track_id: out[i * DET_STRIDE + 6] || null,
    confirmed: Boolean(out[i * DET_STRIDE + 7]),
  }));
  return {
    assigned,
    associations,
    predictions: core.predictions_enabled() ? readPredictions(core) : [],
  };
}

export async function loadTracker(wasmBytes, options = {}) {
  const { instance, module } = await WebAssembly.instantiate(wasmBytes, {});
  if (WebAssembly.Module.imports(module).length) {
    throw Error("Covryn tracker WebAssembly must have no imports.");
  }
  const core = instance.exports;
  if (typeof core.configure === "function") configureTracker(core, options);
  return {
    core,
    configure: next => configureTracker(core, next),
    reset: () => core.reset(),
    setPredictions: enabled => setPredictions(core, enabled),
    update: (time, rows, opts) => updateTracker(core, time, rows, opts),
    predictions: () => readPredictions(core),
  };
}
