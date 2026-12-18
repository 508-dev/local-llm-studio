const state = {
  modality: "image",
  models: [],
  selectedModelByModality: {},
  imageTask: "text-to-image",
  inputImageFile: null,
  inputImageObjectUrl: null,
  status: null,
  jobs: [],
  gallery: [],
  galleryFilter: "all",
  latestRecord: null,
  lastSubmission: null,
  paramValuesByModel: {},
  renderedFormModelKey: null,
};

const els = {
  metricVram: document.getElementById("metricVram"),
  metricLoaded: document.getElementById("metricLoaded"),
  llmMetrics: document.getElementById("llmMetrics"),
  metricDisk: document.getElementById("metricDisk"),
  btnReleaseGpu: document.getElementById("btnReleaseGpu"),
  llmUnloadActions: document.getElementById("llmUnloadActions"),
  btnSignOut: document.getElementById("btnSignOut"),
  modalityTabs: document.getElementById("modalityTabs"),
  modelList: document.getElementById("modelList"),
  selectedModelMeta: document.getElementById("selectedModelMeta"),
  manageModelsDetails: document.getElementById("manageModelsDetails"),
  manageModelsList: document.getElementById("manageModelsList"),
  unavailableSection: document.getElementById("unavailableSection"),
  unavailableModelList: document.getElementById("unavailableModelList"),
  modelSummaryHint: document.getElementById("modelSummaryHint"),
  genForm: document.getElementById("genForm"),
  imageModeRow: document.getElementById("imageModeRow"),
  editImageField: document.getElementById("editImageField"),
  inputImageFile: document.getElementById("inputImageFile"),
  inputImagePreviewWrap: document.getElementById("inputImagePreviewWrap"),
  inputImagePreview: document.getElementById("inputImagePreview"),
  btnClearInputImage: document.getElementById("btnClearInputImage"),
  primaryFields: document.getElementById("primaryFields"),
  sizePresetsField: document.getElementById("sizePresetsField"),
  sizePresets: document.getElementById("sizePresets"),
  seedInput: document.getElementById("param-seed"),
  btnRandomSeed: document.getElementById("btnRandomSeed"),
  chkLockSeed: document.getElementById("chkLockSeed"),
  batchCount: document.getElementById("batchCount"),
  advancedDetails: document.getElementById("advancedDetails"),
  advancedFields: document.getElementById("advancedFields"),
  btnGenerate: document.getElementById("btnGenerate"),
  formError: document.getElementById("formError"),
  activeJobs: document.getElementById("activeJobs"),
  queueCountLabel: document.getElementById("queueCountLabel"),
  latestResult: document.getElementById("latestResult"),
  galleryFilters: document.getElementById("galleryFilters"),
  galleryGrid: document.getElementById("galleryGrid"),
  lightbox: document.getElementById("lightbox"),
  lightboxTitle: document.getElementById("lightboxTitle"),
  lightboxMedia: document.getElementById("lightboxMedia"),
  lightboxActions: document.getElementById("lightboxActions"),
  lightboxMeta: document.getElementById("lightboxMeta"),
};

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  if (res.status === 401) {
    window.location.href = "/login";
    throw new Error("Authentication required");
  }
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

function fmtSeconds(sec) {
  if (sec == null || Number.isNaN(sec)) return "--";
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return m > 0 ? `${m}:${String(rem).padStart(2, "0")}` : `${rem}s`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function strategyDisplay(strategy) {
  return (
    {
      gpu: "GPU",
      model_offload: "offload: slower",
      sequential_offload: "seq offload: very slow",
      cpu: "CPU",
    }[strategy] || strategy || ""
  );
}

function getSelectedModel() {
  const modalityModels = state.models.filter((m) => m.modality === state.modality);
  const chosenKey = state.selectedModelByModality[state.modality];
  let model = modalityModels.find((m) => m.key === chosenKey && m.available);
  if (!model) {
    model =
      modalityModels.find((m) => m.available && (m.status === "loaded" || m.status === "on_disk")) ||
      modalityModels.find((m) => m.available) ||
      null;
    if (model) {
      state.selectedModelByModality[state.modality] = model.key;
    }
  }
  return model;
}

function readCurrentFormValues(model) {
  if (!model) return {};
  const vals = { ...(state.paramValuesByModel[model.key] || {}) };
  for (const spec of model.params || []) {
    if (spec.type === "seed") continue;
    const el = document.getElementById(`param-${spec.name}`);
    if (!el) continue;
    if (spec.type === "boolean") {
      vals[spec.name] = el.checked;
    } else if (spec.type === "int") {
      vals[spec.name] = el.value === "" ? spec.default : parseInt(el.value, 10);
    } else if (spec.type === "number") {
      vals[spec.name] = el.value === "" ? spec.default : parseFloat(el.value);
    } else {
      vals[spec.name] = el.value;
    }
  }
  state.paramValuesByModel[model.key] = vals;
  return vals;
}

function renderStatus() {
  const st = state.status;
  if (!st) return;

  const gpu = st.gpu || {};
  const llmServers = st.llm_servers || [];
  const disk = st.disk || {};
  const worker = st.worker || {};

  if (gpu.available) {
    const limitNote = gpu.vram_limit_gb ? ` (cap ${gpu.vram_limit_gb} GB)` : "";
    els.metricVram.textContent = `VRAM ${gpu.used_gb.toFixed(1)}/${gpu.total_gb.toFixed(1)} GB${limitNote}`;
    els.metricVram.className = `metric ${gpu.free_gb < 10 ? "warn" : ""}`;
    els.metricVram.title = gpu.name || "GPU VRAM used / total";
  } else {
    els.metricVram.textContent = "VRAM: unknown";
    els.metricVram.className = "metric";
    els.metricVram.title = gpu.error || "nvidia-smi unavailable";
  }

  if (worker.loaded_model_name) {
    const cd =
      worker.idle_unload_remaining_s != null ? ` · ${fmtSeconds(worker.idle_unload_remaining_s)}` : " · busy";
    const stratNote =
      worker.loaded_strategy && worker.loaded_strategy !== "gpu"
        ? ` (${strategyDisplay(worker.loaded_strategy)})`
        : "";
    els.metricLoaded.textContent = `${worker.loaded_model_name}${stratNote}${cd}`;
    els.metricLoaded.className = "metric ok";
    els.btnReleaseGpu.hidden = false;
  } else {
    els.metricLoaded.textContent = "No model loaded";
    els.metricLoaded.className = "metric";
    els.btnReleaseGpu.hidden = true;
  }

  // Generic configured LLM server chips (empty when none configured)
  els.llmMetrics.innerHTML = "";
  for (const srv of llmServers) {
    const chip = document.createElement("span");
    chip.className = `metric ${srv.any_loaded ? "warn" : ""}`;
    chip.textContent = `${srv.label}: ${srv.summary}`;
    if (srv.loaded && srv.loaded.length > 0) {
      chip.title = `Loaded: ${srv.loaded.join(", ")}`;
    } else if (srv.sleeping && srv.sleeping.length > 0) {
      chip.title = `Sleeping: ${srv.sleeping.join(", ")}`;
    }
    els.llmMetrics.appendChild(chip);
  }

  const freeGb = disk.free_gb ?? 0;
  els.metricDisk.textContent = `Disk ${freeGb.toFixed(0)} GB free`;
  els.metricDisk.className = `metric ${freeGb < (disk.min_free_gb ?? 20) + 10 ? "warn" : ""}`;

  // Offer manual unload button only for configured servers with loaded models when VRAM is tight
  const selectedModel = getSelectedModel();
  const minNeeded = selectedModel ? selectedModel.min_vram_gb : 12;
  const vramShort = gpu.available && gpu.free_gb < minNeeded;
  els.llmUnloadActions.innerHTML = "";
  if (vramShort) {
    for (const srv of llmServers) {
      if (srv.reachable && srv.any_loaded) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-sm btn-warn";
        btn.textContent = `Unload ${srv.label}`;
        btn.addEventListener("click", () => unloadLlmServer(srv));
        els.llmUnloadActions.appendChild(btn);
      }
    }
  }

  els.btnSignOut.hidden = !st.auth_enabled;
}

function renderModels() {
  const modalityModels = state.models.filter((m) => m.modality === state.modality);
  const availableModels = modalityModels.filter((m) => m.available);
  const unavailableModels = modalityModels.filter((m) => !m.available);
  const selected = getSelectedModel();
  els.modelSummaryHint.textContent = `${availableModels.length} available`;

  els.modelList.innerHTML = "";
  els.unavailableModelList.innerHTML = "";
  els.unavailableSection.hidden = unavailableModels.length === 0;

  const statusTextFor = (m) =>
    ({
      loaded: "Loaded",
      on_disk: "On disk",
      downloading: `${m.download?.percent ?? 0}%`,
      not_downloaded: "Not downloaded",
      unavailable: "Unavailable",
    })[m.status] || m.status;

  for (const m of availableModels) {
    const isSel = Boolean(selected && selected.key === m.key);
    const sizeShort =
      m.disk_gb > 0.05 && m.status !== "not_downloaded" ? `${m.disk_gb} GB` : `~${m.approx_size_gb} GB`;

    const plan = m.planned_strategy;
    let stratBadge = "";
    if (m.status === "loaded" && m.loaded_strategy && m.loaded_strategy !== "gpu" && m.loaded_strategy !== "cpu") {
      stratBadge = `<span class="badge strategy-warn">${escapeHtml(strategyDisplay(m.loaded_strategy))}</span>`;
    } else if (plan && !plan.ok && m.status !== "loaded") {
      stratBadge = `<span class="badge strategy-err" title="${escapeHtml(plan.reason)}">Low mem</span>`;
    } else if (plan && plan.strategy && plan.strategy !== "gpu" && plan.strategy !== "cpu") {
      stratBadge = `<span class="badge strategy-warn" title="${escapeHtml(plan.reason)}">${escapeHtml(plan.label)}</span>`;
    }

    const row = document.createElement("button");
    row.type = "button";
    row.className = `model-row ${isSel ? "selected" : ""}`;
    row.setAttribute("role", "listitem");
    row.setAttribute("aria-pressed", String(isSel));
    row.addEventListener("click", () => selectModel(m.key));

    row.innerHTML = `
      <span class="model-row-main">
        <span class="model-name">${escapeHtml(m.name)}</span>
      </span>
      <span class="model-row-right">
        ${stratBadge}
        <span class="model-size">${escapeHtml(sizeShort)}</span>
        <span class="badge ${escapeHtml(m.status)}">${escapeHtml(statusTextFor(m))}</span>
      </span>
    `;
    els.modelList.appendChild(row);

    if (m.status === "downloading") {
      const dl = m.download || {};
      const wrap = document.createElement("div");
      wrap.className = "dl-progress-wrap";
      wrap.innerHTML = `
        <progress max="100" value="${dl.percent ?? 0}"></progress>
        <span class="small muted">${escapeHtml(m.name)}: ${dl.downloaded_gb ?? 0} / ${dl.expected_gb ?? m.approx_size_gb} GB (${dl.percent ?? 0}%)</span>
      `;
      els.modelList.appendChild(wrap);
    }
  }

  // Single compact line under the picker showing selected model's license, size & planned strategy
  if (selected) {
    const sizeLabel =
      selected.disk_gb > 0.05 && selected.status !== "not_downloaded"
        ? `${selected.disk_gb} GB on disk`
        : `~${selected.approx_size_gb} GB download`;
    const parts = [sizeLabel, selected.license];
    if (selected.supports_image_edit) parts.push("Supports edit");
    const plan = selected.planned_strategy;
    if (selected.status === "loaded" && selected.loaded_strategy) {
      parts.push(`Mode: ${strategyDisplay(selected.loaded_strategy)}`);
    } else if (plan) {
      parts.push(plan.ok ? `Mode: ${plan.label}` : "Needs more VRAM/RAM");
    }
    els.selectedModelMeta.hidden = false;
    els.selectedModelMeta.innerHTML = escapeHtml(parts.join(" · "));
    if (selected.status === "not_downloaded") {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-sm btn-primary";
      btn.style.marginLeft = "0.5rem";
      btn.textContent = `Download (${selected.approx_size_gb} GB)`;
      btn.addEventListener("click", () => startDownload(selected.key));
      els.selectedModelMeta.appendChild(btn);
    }
  } else {
    els.selectedModelMeta.hidden = true;
  }

  // Manage models disclosure (Download / Delete from disk for all available models)
  const allAvailable = state.models.filter((m) => m.available);
  els.manageModelsList.innerHTML = "";
  for (const m of allAvailable) {
    const item = document.createElement("div");
    item.className = "manage-row";
    const sizeText =
      m.disk_gb > 0.05 && m.status !== "not_downloaded" ? `${m.disk_gb} GB on disk` : `~${m.approx_size_gb} GB`;

    const info = document.createElement("div");
    info.className = "manage-row-info";
    info.innerHTML = `
      <span class="model-name">${escapeHtml(m.name)}</span>
      <span class="small muted">${escapeHtml(sizeText)} · ${escapeHtml(m.license)}</span>
    `;
    item.appendChild(info);

    const actions = document.createElement("div");
    actions.className = "model-actions";
    if (m.status === "not_downloaded") {
      const dlBtn = document.createElement("button");
      dlBtn.type = "button";
      dlBtn.className = "btn btn-sm btn-primary";
      dlBtn.textContent = `Download (${m.approx_size_gb} GB)`;
      dlBtn.addEventListener("click", () => startDownload(m.key));
      actions.appendChild(dlBtn);
    } else if (m.status === "downloading") {
      const badge = document.createElement("span");
      badge.className = "badge downloading";
      badge.textContent = `Downloading ${m.download?.percent ?? 0}%`;
      actions.appendChild(badge);
    } else if (m.status === "on_disk") {
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-sm btn-danger";
      delBtn.textContent = "Delete from disk";
      delBtn.addEventListener("click", () => deleteModel(m));
      actions.appendChild(delBtn);
    } else if (m.status === "loaded") {
      const badge = document.createElement("span");
      badge.className = "badge loaded";
      badge.textContent = "Loaded";
      actions.appendChild(badge);
    }
    item.appendChild(actions);
    els.manageModelsList.appendChild(item);
  }

  for (const m of unavailableModels) {
    const card = document.createElement("div");
    card.className = "model-card unavailable";
    card.setAttribute("role", "listitem");
    card.innerHTML = `
      <div class="model-card-top">
        <span class="model-name">${escapeHtml(m.name)}</span>
        <span class="badge unavailable">Unavailable</span>
      </div>
      <div class="model-meta">
        <span>~${escapeHtml(m.approx_size_gb)} GB</span>
        <span>·</span>
        <span>${escapeHtml(m.license)}</span>
      </div>
      <p class="model-reason">${escapeHtml(m.unavailable_reason)}</p>
    `;
    els.unavailableModelList.appendChild(card);
  }

  renderForm();
}

function selectModel(key) {
  const prev = getSelectedModel();
  if (prev) readCurrentFormValues(prev);
  state.selectedModelByModality[state.modality] = key;
  state.renderedFormModelKey = null;
  renderModels();
  renderStatus();
}

function renderForm(force = false) {
  const model = getSelectedModel();
  if (!model) {
    els.genForm.hidden = true;
    return;
  }
  els.genForm.hidden = false;

  const canGenerate = model.status === "on_disk" || model.status === "loaded";
  els.btnGenerate.disabled = !canGenerate;
  els.btnGenerate.textContent = canGenerate
    ? "Generate"
    : model.status === "downloading"
      ? "Downloading model..."
      : "Download model first";

  const showMode = model.modality === "image" && model.supports_image_edit;
  els.imageModeRow.hidden = !showMode;
  if (!showMode) {
    state.imageTask = model.tasks[0] || "text-to-image";
  } else if (state.imageTask !== "text-to-image" && state.imageTask !== "image-edit") {
    state.imageTask = "text-to-image";
  }
  els.editImageField.hidden = !(showMode && state.imageTask === "image-edit");
  for (const btn of els.imageModeRow.querySelectorAll(".seg-btn")) {
    btn.classList.toggle("active", btn.dataset.task === state.imageTask);
  }

  if (!force && state.renderedFormModelKey === model.key) {
    return;
  }
  state.renderedFormModelKey = model.key;

  const saved = state.paramValuesByModel[model.key] || {};
  els.primaryFields.innerHTML = "";
  els.advancedFields.innerHTML = "";

  let advCount = 0;
  for (const spec of model.params || []) {
    if (spec.type === "seed") continue;
    const val = saved[spec.name] !== undefined ? saved[spec.name] : spec.default;
    const wrap = document.createElement("div");
    wrap.className = "field";

    if (spec.type === "boolean") {
      wrap.innerHTML = `
        <label class="checkbox-row">
          <input type="checkbox" id="param-${escapeHtml(spec.name)}" ${val ? "checked" : ""}>
          <span>${escapeHtml(spec.label)}</span>
        </label>
        ${spec.help ? `<span class="field-help">${escapeHtml(spec.help)}</span>` : ""}
      `;
    } else {
      const label = document.createElement("label");
      label.className = "field-label";
      label.htmlFor = `param-${spec.name}`;
      label.textContent = spec.label;
      wrap.appendChild(label);

      let input;
      if (spec.type === "textarea") {
        input = document.createElement("textarea");
        input.rows = spec.rows || 3;
        input.placeholder = spec.placeholder || "";
        input.value = val ?? "";
      } else if (spec.type === "select") {
        input = document.createElement("select");
        for (const ch of spec.choices || []) {
          const opt = document.createElement("option");
          if (typeof ch === "object" && ch !== null) {
            opt.value = String(ch.value);
            opt.textContent = ch.label ?? String(ch.value);
          } else {
            opt.value = String(ch);
            opt.textContent = String(ch);
          }
          if (String(val) === opt.value) opt.selected = true;
          input.appendChild(opt);
        }
      } else if (spec.type === "int" || spec.type === "number") {
        input = document.createElement("input");
        input.type = "number";
        if (spec.min != null) input.min = String(spec.min);
        if (spec.max != null) input.max = String(spec.max);
        if (spec.step != null) input.step = String(spec.step);
        input.value = val ?? "";
      } else {
        input = document.createElement("input");
        input.type = "text";
        input.placeholder = spec.placeholder || "";
        input.value = val ?? "";
      }
      input.id = `param-${spec.name}`;
      input.name = spec.name;
      wrap.appendChild(input);

      if (spec.help) {
        const help = document.createElement("span");
        help.className = "field-help";
        help.textContent = spec.help;
        wrap.appendChild(help);
      }
    }

    if (spec.advanced) {
      els.advancedFields.appendChild(wrap);
      advCount += 1;
    } else {
      els.primaryFields.appendChild(wrap);
    }
  }

  els.advancedDetails.hidden = advCount === 0;

  const presets = model.size_presets || [];
  els.sizePresetsField.hidden = presets.length === 0;
  els.sizePresets.innerHTML = "";
  const curW = parseInt(document.getElementById("param-width")?.value || "", 10);
  const curH = parseInt(document.getElementById("param-height")?.value || "", 10);

  for (const p of presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `pill ${curW === p.width && curH === p.height ? "active" : ""}`;
    btn.textContent = p.label;
    btn.addEventListener("click", () => {
      const wEl = document.getElementById("param-width");
      const hEl = document.getElementById("param-height");
      if (wEl) wEl.value = String(p.width);
      if (hEl) hEl.value = String(p.height);
      for (const other of els.sizePresets.querySelectorAll(".pill")) {
        other.classList.toggle("active", other === btn);
      }
    });
    els.sizePresets.appendChild(btn);
  }
}

function renderJobs() {
  const active = state.jobs.filter((j) => ["queued", "loading", "running"].includes(j.status));
  const recentFailures = state.jobs.filter((j) => j.status === "failed").slice(0, 2);
  const visible = [...active, ...recentFailures];

  els.queueCountLabel.textContent = active.length > 0 ? `${active.length} active` : "Idle";
  els.activeJobs.innerHTML = "";

  const unloadableServers = (state.status?.llm_servers || []).filter((s) => s.reachable && s.can_unload);

  for (const job of visible) {
    const card = document.createElement("div");
    card.className = `job-card ${job.status === "failed" ? "failed" : ""}`;

    const qText = job.status === "queued" && job.queue_position ? `Queued #${job.queue_position}` : job.stage;
    const head = document.createElement("div");
    head.className = "job-card-head";
    head.innerHTML = `
      <strong>${escapeHtml(job.model_name)}</strong>
      <span class="muted">${escapeHtml(qText)}</span>
    `;
    card.appendChild(head);

    if (job.status === "running" || job.status === "loading" || job.status === "queued") {
      if (job.total_steps > 0) {
        const prog = document.createElement("progress");
        prog.max = job.total_steps;
        prog.value = job.step;
        card.appendChild(prog);

        const meta = document.createElement("div");
        meta.className = "job-card-head small muted";
        const eta = job.eta_s != null ? `ETA ${fmtSeconds(job.eta_s)}` : "";
        meta.innerHTML = `<span>Step ${job.step} / ${job.total_steps}</span><span>${escapeHtml(eta)}</span>`;
        card.appendChild(meta);
      } else if (job.status === "loading" || job.status === "running") {
        const prog = document.createElement("progress");
        card.appendChild(prog);
      }

      const actions = document.createElement("div");
      actions.className = "result-actions";
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "btn btn-sm btn-danger";
      cancelBtn.textContent = "Cancel";
      cancelBtn.addEventListener("click", () => cancelJob(job.id));
      actions.appendChild(cancelBtn);
      card.appendChild(actions);
    } else if (job.status === "failed") {
      const err = document.createElement("p");
      err.className = "job-error-text";
      err.textContent = job.error || "Job failed";
      card.appendChild(err);

      if (
        (job.error_code === "INSUFFICIENT_VRAM" || job.error_code === "CUDA_OOM") &&
        unloadableServers.length > 0
      ) {
        const actions = document.createElement("div");
        actions.className = "result-actions";
        for (const srv of unloadableServers) {
          const retryBtn = document.createElement("button");
          retryBtn.type = "button";
          retryBtn.className = "btn btn-sm btn-warn";
          retryBtn.textContent = `Unload ${srv.label} models & retry`;
          retryBtn.addEventListener("click", () => unloadLlmAndRetry(srv, job));
          actions.appendChild(retryBtn);
        }
        card.appendChild(actions);
      }
    }

    els.activeJobs.appendChild(card);
  }
}

function buildMediaElement(record) {
  const out = record.output;
  if (record.modality === "image") {
    const img = document.createElement("img");
    img.src = out.url;
    img.alt = record.params?.prompt || "Generated image";
    img.loading = "lazy";
    return img;
  }
  if (record.modality === "video") {
    const vid = document.createElement("video");
    vid.src = out.url;
    vid.controls = true;
    vid.playsInline = true;
    vid.loop = true;
    return vid;
  }
  const aud = document.createElement("audio");
  aud.src = out.url;
  aud.controls = true;
  return aud;
}

function renderLatestResult() {
  const rec = state.latestRecord;
  if (!rec) {
    els.latestResult.innerHTML = `<div class="empty-state"><p>Generated media will appear here.</p></div>`;
    return;
  }
  els.latestResult.innerHTML = "";
  const frame = document.createElement("div");
  frame.className = "media-frame";
  frame.appendChild(buildMediaElement(rec));
  els.latestResult.appendChild(frame);

  const actions = document.createElement("div");
  actions.className = "result-actions";

  const dl = document.createElement("a");
  dl.className = "btn btn-sm btn-primary";
  dl.href = rec.output.url;
  dl.download = rec.output.filename;
  dl.textContent = "Download";
  actions.appendChild(dl);

  const reuse = document.createElement("button");
  reuse.type = "button";
  reuse.className = "btn btn-sm";
  reuse.textContent = "Reuse settings";
  reuse.addEventListener("click", () => reuseSettings(rec));
  actions.appendChild(reuse);

  if (rec.modality === "image") {
    const useEdit = document.createElement("button");
    useEdit.type = "button";
    useEdit.className = "btn btn-sm";
    useEdit.textContent = "Edit this";
    useEdit.addEventListener("click", () => loadOutputAsEditInput(rec));
    actions.appendChild(useEdit);
  }

  const del = document.createElement("button");
  del.type = "button";
  del.className = "btn btn-sm btn-danger";
  del.textContent = "Delete";
  del.addEventListener("click", () => deleteGalleryItem(rec.job_id));
  actions.appendChild(del);

  els.latestResult.appendChild(actions);

  const cap = document.createElement("p");
  cap.className = "result-caption";
  const dims =
    rec.output.width && rec.output.height
      ? `${rec.output.width}×${rec.output.height}`
      : rec.output.duration_s
        ? `${rec.output.duration_s}s`
        : "";
  const strat = rec.memory_strategy ? ` · ${strategyDisplay(rec.memory_strategy)}` : "";
  cap.textContent = `${rec.model_name} · ${dims} · seed ${rec.params?.seed ?? "--"} · ${rec.timings?.generation_s ?? "--"}s · peak ${rec.peak_vram_gb ?? "--"} GB${strat}`;
  els.latestResult.appendChild(cap);
}

function renderGallery() {
  const items = state.gallery.filter(
    (it) => state.galleryFilter === "all" || it.modality === state.galleryFilter
  );
  els.galleryGrid.innerHTML = "";
  if (items.length === 0) {
    els.galleryGrid.innerHTML = `<p class="muted small">No outputs yet.</p>`;
    return;
  }

  for (const rec of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "gallery-item";
    btn.addEventListener("click", () => openLightbox(rec));

    const thumb = document.createElement("div");
    thumb.className = "gallery-thumb";
    if (rec.modality === "image") {
      const img = document.createElement("img");
      img.src = rec.output.url;
      img.alt = rec.params?.prompt || "Output";
      img.loading = "lazy";
      thumb.appendChild(img);
    } else if (rec.modality === "video") {
      const vid = document.createElement("video");
      vid.src = rec.output.url;
      vid.muted = true;
      vid.preload = "metadata";
      thumb.appendChild(vid);
    } else {
      thumb.innerHTML = `<div class="audio-thumb"><span>AUDIO</span><span class="small muted">${rec.output.duration_s ?? "--"}s WAV</span></div>`;
    }
    btn.appendChild(thumb);

    const cap = document.createElement("div");
    cap.className = "gallery-caption";
    cap.innerHTML = `
      <span class="gallery-prompt">${escapeHtml(rec.params?.prompt || "(no prompt)")}</span>
      <span class="gallery-sub">${escapeHtml(rec.model_name)} · ${escapeHtml(rec.date)}</span>
    `;
    btn.appendChild(cap);
    els.galleryGrid.appendChild(btn);
  }
}

function openLightbox(rec) {
  els.lightboxTitle.textContent = `${rec.model_name} (${rec.task})`;
  els.lightboxMedia.innerHTML = "";
  els.lightboxMedia.appendChild(buildMediaElement(rec));

  els.lightboxActions.innerHTML = "";
  const dl = document.createElement("a");
  dl.className = "btn btn-sm btn-primary";
  dl.href = rec.output.url;
  dl.download = rec.output.filename;
  dl.textContent = "Download";
  els.lightboxActions.appendChild(dl);

  const reuse = document.createElement("button");
  reuse.type = "button";
  reuse.className = "btn btn-sm";
  reuse.textContent = "Reuse settings";
  reuse.addEventListener("click", () => {
    els.lightbox.close();
    reuseSettings(rec);
  });
  els.lightboxActions.appendChild(reuse);

  if (rec.modality === "image") {
    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "btn btn-sm";
    editBtn.textContent = "Edit this";
    editBtn.addEventListener("click", () => {
      els.lightbox.close();
      loadOutputAsEditInput(rec);
    });
    els.lightboxActions.appendChild(editBtn);
  }

  const del = document.createElement("button");
  del.type = "button";
  del.className = "btn btn-sm btn-danger";
  del.textContent = "Delete";
  del.addEventListener("click", async () => {
    await deleteGalleryItem(rec.job_id);
    els.lightbox.close();
  });
  els.lightboxActions.appendChild(del);

  const rows = [
    ["Model", rec.model_name],
    ["Task", rec.task],
    ["Created", new Date(rec.created_at).toLocaleString()],
    ["Seed", rec.params?.seed ?? "--"],
    ["Timings", `load ${rec.timings?.cold_load_s ?? 0}s · gen ${rec.timings?.generation_s ?? 0}s`],
    ["Peak VRAM", `${rec.peak_vram_gb ?? "--"} GB`],
  ];
  if (rec.memory_strategy) {
    rows.push(["Strategy", strategyDisplay(rec.memory_strategy)]);
  }
  if (rec.peak_ram_gb != null) {
    rows.push(["Peak RAM", `${rec.peak_ram_gb} GB`]);
  }
  if (rec.vae_tiling != null) {
    rows.push(["VAE tiling", rec.vae_tiling ? "yes" : "no"]);
  }
  if (rec.output.width && rec.output.height) {
    rows.push(["Resolution", `${rec.output.width}×${rec.output.height}`]);
  }
  if (rec.output.duration_s != null) {
    rows.push(["Duration", `${rec.output.duration_s}s`]);
  }
  for (const [k, v] of Object.entries(rec.params || {})) {
    if (k === "seed" || v === "" || v == null) continue;
    rows.push([k, String(v)]);
  }

  els.lightboxMeta.innerHTML = rows
    .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`)
    .join("");

  els.lightbox.showModal();
}

function reuseSettings(rec) {
  switchModality(rec.modality);
  state.selectedModelByModality[rec.modality] = rec.model_key;
  state.paramValuesByModel[rec.model_key] = { ...(rec.params || {}) };
  if (rec.params?.seed != null) {
    els.seedInput.value = String(rec.params.seed);
    els.chkLockSeed.checked = true;
  }
  state.renderedFormModelKey = null;
  renderModels();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function loadOutputAsEditInput(rec) {
  const resp = await fetch(rec.output.url);
  const blob = await resp.blob();
  const file = new File([blob], rec.output.filename, { type: blob.type || "image/png" });
  setInputImage(file);
  switchModality("image");
  state.imageTask = "image-edit";
  renderForm(true);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function setInputImage(file) {
  if (state.inputImageObjectUrl) {
    URL.revokeObjectURL(state.inputImageObjectUrl);
    state.inputImageObjectUrl = null;
  }
  state.inputImageFile = file;
  if (file) {
    state.inputImageObjectUrl = URL.createObjectURL(file);
    els.inputImagePreview.src = state.inputImageObjectUrl;
    els.inputImagePreviewWrap.hidden = false;
  } else {
    els.inputImageFile.value = "";
    els.inputImagePreviewWrap.hidden = true;
  }
}

function switchModality(modality) {
  const prev = getSelectedModel();
  if (prev) readCurrentFormValues(prev);
  state.modality = modality;
  state.renderedFormModelKey = null;

  for (const tab of els.modalityTabs.querySelectorAll('[role="tab"]')) {
    const active = tab.dataset.modality === modality;
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
  }
  renderModels();
  renderStatus();
}

async function startDownload(modelKey) {
  try {
    await apiJson(`/api/models/${encodeURIComponent(modelKey)}/download`, { method: "POST" });
    await refreshModels();
  } catch (err) {
    alert(err.message);
  }
}

async function deleteModel(model) {
  if (!confirm(`Delete ${model.name} (${model.disk_gb || model.approx_size_gb} GB) from disk?`)) {
    return;
  }
  try {
    await apiJson(`/api/models/${encodeURIComponent(model.key)}`, { method: "DELETE" });
    await Promise.all([refreshModels(), refreshStatus()]);
  } catch (err) {
    alert(err.message);
  }
}

async function cancelJob(jobId) {
  try {
    await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
    await refreshJobs();
  } catch (err) {
    alert(err.message);
  }
}

async function deleteGalleryItem(jobId) {
  try {
    await apiJson(`/api/gallery/${encodeURIComponent(jobId)}`, { method: "DELETE" });
    if (state.latestRecord?.job_id === jobId) {
      state.latestRecord = null;
      renderLatestResult();
    }
    await refreshGallery();
  } catch (err) {
    alert(err.message);
  }
}

async function unloadLlmServer(srv) {
  if (!confirm(`Unload loaded models from ${srv.label}?`)) return;
  try {
    await apiJson("/api/gpu/unload-llm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ server_id: srv.id }),
    });
    await Promise.all([refreshStatus(), refreshModels()]);
  } catch (err) {
    alert(`Unload ${srv.label} failed: ${err.message}`);
  }
}

async function unloadLlmAndRetry(srv, failedJob) {
  try {
    await apiJson("/api/gpu/unload-llm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ server_id: srv.id }),
    });
    await Promise.all([refreshStatus(), refreshModels()]);
    if (state.lastSubmission && state.lastSubmission.modelKey === failedJob.model_key) {
      await submitJobPayload(state.lastSubmission);
    } else {
      await submitJobPayload({
        modelKey: failedJob.model_key,
        task: failedJob.task,
        params: failedJob.params,
        batchCount: 1,
        imageFile: null,
      });
    }
  } catch (err) {
    alert(`Unload ${srv.label} failed: ${err.message}`);
  }
}

async function submitJobPayload({ modelKey, task, params, batchCount, imageFile }) {
  const fd = new FormData();
  fd.append("model_key", modelKey);
  fd.append("task", task);
  fd.append("params", JSON.stringify(params));
  fd.append("batch_count", String(batchCount));
  if (imageFile) {
    fd.append("image", imageFile);
  }
  const data = await apiJson("/api/jobs", { method: "POST", body: fd });
  state.lastSubmission = { modelKey, task, params, batchCount, imageFile };
  await refreshJobs();
  return data;
}

els.genForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.formError.hidden = true;

  const model = getSelectedModel();
  if (!model) return;
  const params = readCurrentFormValues(model);

  const seedRaw = els.seedInput.value.trim();
  if (els.chkLockSeed.checked && seedRaw !== "") {
    params.seed = parseInt(seedRaw, 10);
  } else if (seedRaw !== "") {
    params.seed = parseInt(seedRaw, 10);
  } else {
    params.seed = -1;
  }

  const task =
    model.modality === "image" && model.supports_image_edit
      ? state.imageTask
      : model.tasks[0] || "text-to-image";

  const imageFile = task === "image-edit" ? state.inputImageFile : null;
  if (task === "image-edit" && !imageFile) {
    els.formError.textContent = "Please choose an input image for editing.";
    els.formError.hidden = false;
    return;
  }

  try {
    await submitJobPayload({
      modelKey: model.key,
      task,
      params,
      batchCount: parseInt(els.batchCount.value, 10) || 1,
      imageFile,
    });
    if (!els.chkLockSeed.checked) {
      els.seedInput.value = "";
    }
  } catch (err) {
    els.formError.textContent = err.message;
    els.formError.hidden = false;
  }
});

// Event bindings
els.modalityTabs.addEventListener("click", (e) => {
  const tab = e.target.closest('[role="tab"]');
  if (tab) switchModality(tab.dataset.modality);
});

els.modalityTabs.addEventListener("keydown", (e) => {
  const tabs = [...els.modalityTabs.querySelectorAll('[role="tab"]')];
  const idx = tabs.indexOf(document.activeElement);
  if (idx < 0) return;
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    e.preventDefault();
    const next = tabs[(idx + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
    next.focus();
    switchModality(next.dataset.modality);
  }
});

els.imageModeRow.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  state.imageTask = btn.dataset.task;
  renderForm(false);
});

els.inputImageFile.addEventListener("change", () => {
  const file = els.inputImageFile.files?.[0] || null;
  setInputImage(file);
});

els.btnClearInputImage.addEventListener("click", () => setInputImage(null));

els.btnRandomSeed.addEventListener("click", () => {
  els.seedInput.value = String(Math.floor(Math.random() * 2147483647));
});

els.btnReleaseGpu.addEventListener("click", async () => {
  try {
    await apiJson("/api/gpu/release", { method: "POST" });
    await Promise.all([refreshStatus(), refreshModels()]);
  } catch (err) {
    alert(err.message);
  }
});

els.btnSignOut.addEventListener("click", async () => {
  try {
    await apiJson("/auth/logout", { method: "POST" });
    window.location.href = "/login";
  } catch (err) {
    alert(err.message);
  }
});

els.galleryFilters.addEventListener("click", (e) => {
  const pill = e.target.closest(".pill");
  if (!pill) return;
  state.galleryFilter = pill.dataset.filter;
  for (const p of els.galleryFilters.querySelectorAll(".pill")) {
    p.classList.toggle("active", p === pill);
  }
  renderGallery();
});

// Fallback light-dismiss for browsers without <dialog closedby="any">
if (!("closedBy" in HTMLDialogElement.prototype)) {
  const outside = (e, dialog) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  let pressedOutside = false;
  els.lightbox.addEventListener("pointerdown", (e) => {
    pressedOutside = outside(e, els.lightbox);
  });
  els.lightbox.addEventListener("pointerup", (e) => {
    if (pressedOutside && outside(e, els.lightbox)) els.lightbox.close();
  });
}

// Polling
let lastCompletedJobId = null;

async function refreshStatus() {
  state.status = await apiJson("/api/status");
  renderStatus();
}

async function refreshModels() {
  const data = await apiJson("/api/models");
  state.models = data.models || [];
  renderModels();
}

async function refreshJobs() {
  const data = await apiJson("/api/jobs?limit=20");
  state.jobs = data.jobs || [];
  renderJobs();

  const newestDone = state.jobs.find((j) => j.status === "completed" && j.record);
  if (newestDone && newestDone.id !== lastCompletedJobId) {
    lastCompletedJobId = newestDone.id;
    state.latestRecord = newestDone.record;
    renderLatestResult();
    await refreshGallery();
  }
}

async function refreshGallery() {
  const data = await apiJson("/api/gallery?limit=200");
  state.gallery = data.items || [];
  if (!state.latestRecord && state.gallery.length > 0) {
    state.latestRecord = state.gallery[0];
    renderLatestResult();
  }
  renderGallery();
}

async function boot() {
  await Promise.all([refreshModels(), refreshStatus(), refreshJobs(), refreshGallery()]);
  setInterval(async () => {
    try {
      await Promise.all([refreshStatus(), refreshJobs()]);
      const anyDownloading = state.models.some((m) => m.status === "downloading");
      const loadedChanged = state.models.some(
        (m) => (m.status === "loaded") !== (state.status?.worker?.loaded_model_key === m.key)
      );
      if (anyDownloading || loadedChanged) {
        await refreshModels();
      }
    } catch {
      // ignore transient poll errors
    }
  }, 1000);
}

boot();
