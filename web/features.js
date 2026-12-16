// FurFund — raw listing fields -> the 40-number feature vector the model expects.
//
// This is a line-by-line port of featurize() in notebooks/furfund_v1_reproduce.ipynb. The category
// integer codes come from catalog.json, which the notebook exports from the same training frame, so
// a record typed into the form gets exactly the row scikit-learn would have produced.
// web/tests/selftest.html compares this port against the notebook's own output for every preset.

const num = (v, d = 0) => (typeof v === "number" && Number.isFinite(v) ? v : d);

export function featurize(record, model, catalog) {
  const codes = catalog.codes || {};
  const breedType = {};
  for (const b of catalog.breeds || []) breedType[b.id] = b.type;

  const code = (col, v) => {
    const m = codes[col];
    if (!m) return 0;
    const c = m[String(v)];
    return Number.isFinite(c) ? c : 0;
  };

  const desc = String(record.Description ?? "").trim();
  const words = desc.length ? desc.split(/\s+/).length : 0;
  const age = num(record.Age);
  const fee = num(record.Fee);
  const photos = num(record.PhotoAmt);
  const videos = num(record.VideoAmt);
  const name = record.Name == null ? "" : String(record.Name).trim();

  const ageBin = age <= 2 ? 0 : age <= 6 ? 1 : age <= 12 ? 2 : age <= 24 ? 3 : age <= 60 ? 4 : age <= 1000 ? 5 : 0;
  const feeBand = fee <= 0 ? 0 : fee <= 50 ? 1 : fee <= 100 ? 2 : fee <= 200 ? 3 : fee <= 100000 ? 4 : 0;
  const colors = [record.Color1, record.Color2, record.Color3].map((v) => num(v));
  const unknownHealth = ["Vaccinated", "Dewormed", "Sterilized"].filter((k) => num(record[k]) === 3).length;

  const f = {
    type: code("type", record.Type),
    age_log: Math.log1p(age),
    age_missing_or_zero: age <= 0 ? 1 : 0,
    age_bin: ageBin,
    breed1: code("breed1", record.Breed1),
    breed2: num(record.Breed2),
    is_mixed: num(record.Breed2) > 0 ? 1 : 0,
    purebred_flag: breedType[num(record.Breed1)] === 1 ? 1 : 0,
    gender: code("gender", record.Gender),
    color1: code("color1", record.Color1),
    color2: code("color2", record.Color2),
    color3: code("color3", record.Color3),
    n_colors: colors.filter((v) => v > 0).length,
    maturitysize: code("maturitysize", record.MaturitySize),
    furlength: code("furlength", record.FurLength),
    vaccinated: code("vaccinated", record.Vaccinated),
    dewormed: code("dewormed", record.Dewormed),
    sterilized: code("sterilized", record.Sterilized),
    health: code("health", record.Health),
    unknown_health_fields: unknownHealth,
    quantity: num(record.Quantity, 1),
    fee: fee,
    is_free: fee === 0 ? 1 : 0,
    fee_band: feeBand,
    state: code("state", record.State),
    video_amt: videos,
    has_video: videos > 0 ? 1 : 0,
    photo_amt: photos,
    photo_log: Math.log1p(photos),
    no_photo: photos === 0 ? 1 : 0,
    photo_many: photos >= 8 ? 1 : 0,
    desc_words: words,
    desc_chars: desc.length,
    desc_short: words < 20 ? 1 : 0,
    desc_has_number: /\d/.test(desc) ? 1 : 0,
    desc_has_contact: /01\d[\-\s]?\d{3,4}[\-\s]?\d{4}/.test(desc) ? 1 : 0,
    desc_malay: /\b(?:dan|yang|untuk|kucing|anjing|kami|ini)\b/i.test(desc) ? 1 : 0,
    desc_exclaim: Math.min((desc.match(/!/g) || []).length, 5),
    name_present: name ? 1 : 0,
    name_len: name.length,
  };

  return model.features.map((k) => num(f[k]));
}
