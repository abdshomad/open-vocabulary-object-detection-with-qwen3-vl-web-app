let currentMediaFile = null;
let currentMediaKind = "image";
let currentPreviewURL = null;

const originalPreviewImage = document.getElementById("original-preview-image");
const originalPreviewVideo = document.getElementById("original-preview-video");
const annotatedPreviewImage = document.getElementById("annotated-preview-image");
const annotatedPreviewVideo = document.getElementById("annotated-preview-video");
const selectedSourceLabel = document.getElementById("selected-source");
const responseOutput = document.getElementById("response-output");
const progressStatus = document.getElementById("progress-status");
const progressText = document.getElementById("progress-text");
const downloadArea = document.getElementById("download-area");
const resultDownloadLink = document.getElementById("result-download-link");

function revokePreviewURL() {
  if (!originalPreviewVideo.hidden) {
    originalPreviewVideo.pause();
    originalPreviewVideo.removeAttribute("src");
    originalPreviewVideo.load();
  }
  if (currentPreviewURL) {
    URL.revokeObjectURL(currentPreviewURL);
    currentPreviewURL = null;
  }
}

function resetAnnotatedPreview(message = "Annotated preview will appear here.") {
  if (!annotatedPreviewVideo.hidden) {
    annotatedPreviewVideo.pause();
    annotatedPreviewVideo.removeAttribute("src");
    annotatedPreviewVideo.load();
  }
  annotatedPreviewVideo.hidden = true;
  annotatedPreviewImage.hidden = false;
  annotatedPreviewImage.src = "";
  annotatedPreviewImage.alt = message;
}

function hideDownloadLink() {
  downloadArea.hidden = true;
  resultDownloadLink.removeAttribute("href");
  resultDownloadLink.removeAttribute("download");
}

function showDownloadLink(url, filename) {
  downloadArea.hidden = false;
  resultDownloadLink.href = url;
  resultDownloadLink.download = filename || "detection-result.mp4";
  resultDownloadLink.textContent = `Download ${filename || "detection result"}`;
}

function showProgressMessage(message) {
  progressStatus.hidden = false;
  progressText.textContent = message;
}

function updateProgress(current, total, { complete = false } = {}) {
  progressStatus.hidden = false;
  const safeTotal = total || current || 0;
  const suffix = complete ? " (complete)" : "";
  progressText.textContent = `Processing frame ${current} / ${safeTotal}${suffix}`;
}

function resetProgress() {
  progressStatus.hidden = true;
  progressText.textContent = "";
}

function setCurrentMediaFile(file, label) {
  currentMediaFile = file;
  currentMediaKind = file?.type?.startsWith("video/") ? "video" : "image";
  revokePreviewURL();
  currentPreviewURL = URL.createObjectURL(file);

  if (currentMediaKind === "video") {
    originalPreviewVideo.hidden = false;
    originalPreviewImage.hidden = true;
    originalPreviewVideo.src = currentPreviewURL;
    originalPreviewVideo.load();
  } else {
    originalPreviewImage.hidden = false;
    originalPreviewVideo.hidden = true;
    originalPreviewImage.src = currentPreviewURL;
    originalPreviewImage.alt = label;
  }

  selectedSourceLabel.textContent = label;
  resetAnnotatedPreview();
  hideDownloadLink();
  resetProgress();
}

function setAnnotatedPreview(kind, src, alt = "Detection overlay") {
  if (kind === "video") {
    annotatedPreviewVideo.hidden = false;
    annotatedPreviewImage.hidden = true;
    annotatedPreviewVideo.src = src;
    annotatedPreviewVideo.load();
  } else {
    annotatedPreviewImage.hidden = false;
    annotatedPreviewVideo.hidden = true;
    annotatedPreviewImage.src = src;
    annotatedPreviewImage.alt = alt;
  }
}

async function fetchSampleMedia() {
  try {
    const res = await fetch("/sample-media");
    if (!res.ok) throw new Error("Failed to load samples");
    const samples = await res.json();
    const grid = document.getElementById("sample-grid");
    grid.innerHTML = "";

    samples.forEach((sample) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample-card";
      if (sample.media_type === "video") {
        button.classList.add("video");
      }

      const thumb = document.createElement("img");
      thumb.src = sample.thumbnail_url || sample.url;
      thumb.alt = `${sample.name} thumbnail`;

      const label = document.createElement("span");
      label.textContent = sample.name;

      button.appendChild(thumb);
      button.appendChild(label);
      button.addEventListener("click", () => handleSampleSelection(sample));
      grid.appendChild(button);
    });
  } catch (error) {
    console.error("Sample fetch error:", error);
  }
}

async function handleSampleSelection(sample) {
  try {
    const res = await fetch(sample.download_url || sample.url);
    if (!res.ok) throw new Error("Failed to download sample");
    const blob = await res.blob();
    const fallbackExtension = sample.media_type === "video" ? "mp4" : "jpg";
    const extension = sample.filename?.split(".").pop() || fallbackExtension;
    const fallbackMime =
      sample.media_type === "video" ? "video/mp4" : "image/jpeg";
    const file = new File([blob], `${sample.name}.${extension}`, {
      type: sample.mime_type || blob.type || fallbackMime,
    });
    setCurrentMediaFile(file, `Sample ${sample.media_type}: ${sample.name}`);
    document.getElementById("image-input").value = "";
    if (sample.selection_text) {
      const targetInput = document.getElementById("target-input");
      targetInput.value = sample.selection_text;
    }
  } catch (error) {
    console.error("Sample selection error:", error);
    alert("Unable to load sample. Please try again.");
  }
}

async function fetchTargetSuggestions() {
  const datalist = document.getElementById("target-suggestions");
  if (!datalist) {
    return;
  }
  try {
    const res = await fetch("/sample-targets");
    if (!res.ok) throw new Error("Failed to load target suggestions");
    const data = await res.json();
    const targets = Array.isArray(data) ? data : data.targets || [];
    datalist.innerHTML = "";
    targets.forEach((target) => {
      const option = document.createElement("option");
      option.value = target;
      datalist.appendChild(option);
    });
  } catch (error) {
    console.error("Target suggestion error:", error);
  }
}

function handleDetectionResult(data) {
  responseOutput.textContent = JSON.stringify(data, null, 2);

  if (data.media_kind === "video" && data.video?.result_video_url) {
    setAnnotatedPreview("video", data.video.result_video_url);
    showDownloadLink(
      data.video.result_video_url,
      data.video.result_video_filename
    );
    return;
  }

  if (data.annotated_image_base64) {
    const mime = data.annotated_image_format || "jpeg";
    setAnnotatedPreview(
      "image",
      `data:image/${mime};base64,${data.annotated_image_base64}`
    );
    hideDownloadLink();
  } else {
    resetAnnotatedPreview("No annotations returned.");
    hideDownloadLink();
  }
}

async function submitImageDetection(formData) {
  const res = await fetch("/detect", {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const message = await res.text();
    throw new Error(message || "Detection failed");
  }

  const data = await res.json();
  handleDetectionResult(data);
}

async function submitVideoDetection(formData) {
  const res = await fetch("/detect", {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const message = await res.text();
    throw new Error(message || "Detection failed");
  }

  if (!res.body) {
    throw new Error("Streaming not supported in this browser.");
  }

  showProgressMessage("Preparing video detection...");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalPayload = null;

  const processMessage = (message) => {
    if (message.type === "meta") {
      if (message.total_frames) {
        updateProgress(0, message.total_frames);
      } else {
        showProgressMessage("Processing video frames...");
      }
      return;
    }

    if (message.type === "progress") {
      updateProgress(
        message.current_frame,
        message.total_frames || message.current_frame
      );
      return;
    }

    if (message.type === "result" && message.data) {
      finalPayload = message.data;
      updateProgress(
        message.data?.video?.total_frames || 0,
        message.data?.video?.total_frames || 0,
        { complete: true }
      );
    }
  };

  const flushBuffer = (isFinal = false) => {
    let newlineIndex;
    while ((newlineIndex = buffer.indexOf("\n")) !== -1) {
      const raw = buffer.slice(0, newlineIndex).trim();
      buffer = buffer.slice(newlineIndex + 1);
      if (!raw) continue;
      processMessage(JSON.parse(raw));
    }
    if (isFinal) {
      const remainder = buffer.trim();
      if (remainder) {
        processMessage(JSON.parse(remainder));
      }
      buffer = "";
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (value) {
      buffer += decoder.decode(value, { stream: !done });
      flushBuffer(false);
    }
    if (done) {
      buffer += decoder.decode();
      flushBuffer(true);
      break;
    }
  }

  if (!finalPayload) {
    throw new Error("Video detection did not return a result.");
  }

  handleDetectionResult(finalPayload);
}

async function submitDetection(event) {
  event.preventDefault();

  const targetInput = document.getElementById("target-input");
  const maxTokensInput = document.getElementById("max-tokens");

  if (!currentMediaFile) {
    responseOutput.textContent = "Error: Please upload or select a media file first.";
    return;
  }

  if (!targetInput.value.trim()) {
    responseOutput.textContent = "Error: Please describe what to detect.";
    return;
  }

  responseOutput.textContent = "Running detection...";
  resetAnnotatedPreview("Processing...");
  hideDownloadLink();

  const formData = new FormData();
  formData.append(
    "file",
    currentMediaFile,
    currentMediaFile.name || "upload.bin"
  );
  formData.append("target", targetInput.value.trim());
  formData.append("max_new_tokens", maxTokensInput.value || "512");

  try {
    if (currentMediaKind === "video") {
      await submitVideoDetection(formData);
    } else {
      await submitImageDetection(formData);
    }
  } catch (error) {
    responseOutput.textContent = `Error: ${error.message}`;
    resetAnnotatedPreview("Detection failed.");
    hideDownloadLink();
    resetProgress();
  }
}

function handleFileInputChange(event) {
  const file = event.target.files?.[0];
  if (file) {
    setCurrentMediaFile(file, `Upload: ${file.name}`);
  }
}

function init() {
  document
    .getElementById("detect-form")
    .addEventListener("submit", submitDetection);
  document
    .getElementById("image-input")
    .addEventListener("change", handleFileInputChange);
  fetchSampleMedia();
  fetchTargetSuggestions();
}

window.addEventListener("DOMContentLoaded", init);
