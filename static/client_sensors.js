/* Privacy-safe browser-side Vision (MediaPipe FaceLandmarker) & Audio (Web Audio RMS/ZCR) sensors.
 *
 * RA 10173 Privacy Guarantees:
 *   - Runs 100% inside the participant's browser tab.
 *   - Zero video frames and zero audio recordings ever leave the device.
 *   - Only lightweight scalar metrics (head yaw/pitch, gaze-away sec, AU4 brow furrow,
 *     audio RMS/ZCR, sigh/exclamation counts) are sent to the app over NiceGUI events.
 *   - Turning Cam or Mic off immediately stops hardware MediaStreamTracks (camera LED off).
 */
(function () {
  if (window.EmpathySensors) return;

  const MP_ESM_URLS = [
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm',
    'https://unpkg.com/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs',
  ];
  const MP_WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
  const MODEL_URL = '/assets/face_landmarker.task';

  function round(v, d) {
    const p = Math.pow(10, d || 2);
    return Math.round(v * p) / p;
  }

  function median(arr) {
    if (!arr.length) return 0;
    const s = arr.slice().sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }

  function inCrossOriginIframe() {
    try {
      return window.self !== window.top && window.top.location.origin !== window.location.origin;
    } catch (_) {
      return true;
    }
  }

  function formatMediaError(err, kind) {
    const name = (err && err.name) || '';
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      if (inCrossOriginIframe()) {
        return `${kind} blocked in embed — open direct URL`;
      }
      return `${kind} permission denied`;
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return `No ${kind.toLowerCase()} found`;
    }
    if (name === 'NotReadableError' || name === 'TrackStartError') {
      return `${kind} busy in another app`;
    }
    return (err && err.message) ? String(err.message).slice(0, 60) : `${kind} unavailable`;
  }

  // ---- Shared config ----
  let eventName = null;
  let emitTimer = null;
  let visionCfg = {
    pollIntervalMs: 250,
    minAwayStreakSec: 1.5,
    browFrustrationThreshold: 0.42,
    browFrustrationSec: 2.5,
  };
  let audioCfg = {
    blockDurationMs: 120,
    speechRmsThreshold: 0.006,
    burstRatio: 8.0,
    exclamationRmsMin: 0.032,
    sighRmsMin: 0.0045,
    sighRmsMax: 0.025,
    sighZcrMin: 0.14,
    exclamationMinSec: 0.18,
    sighMinSec: 0.35,
    burstMaxSec: 2.5,
    cooldownSec: 4.0,
  };

  // ---- Vision state ----
  let wantVision = false;
  let visionStarting = false;
  let visionStream = null;
  let visionVideo = null;
  let landmarker = null;
  let landmarkerPromise = null;
  let visionLoopTimer = null;
  let lastVideoTime = -1;

  let yawCenter = 0.0;
  let pitchCenter = 0.22;
  let calibrated = false;
  let calibrating = false;
  let calibYaws = [];
  let calibPitches = [];

  let cumAwaySec = 0.0;
  let awaySince = null;
  let currentStreakCounted = false;
  let longestStreakSec = 0.0;
  let streakCount = 0;
  let frustSince = null;

  let visionSnap = makeEmptyVision('');

  function makeEmptyVision(err) {
    return {
      camera_ok: false,
      model_loaded: Boolean(landmarker),
      face_detected: null,
      looking_at_screen: null,
      head_yaw: null,
      head_pitch: null,
      gaze_away_sec: null,
      current_gaze_away_sec: null,
      longest_gaze_away_sec: null,
      gaze_away_streak_count: null,
      brow_down_score: null,
      mouth_press_score: null,
      facial_frustration_sec: 0.0,
      facial_frustrated: false,
      calibrated: calibrated,
      error: err || '',
    };
  }

  async function ensureLandmarker() {
    if (landmarker) return landmarker;
    if (landmarkerPromise) return landmarkerPromise;
    landmarkerPromise = (async () => {
      let mod = null;
      let lastErr = null;
      for (const url of MP_ESM_URLS) {
        try {
          mod = await import(url);
          if (mod && mod.FilesetResolver && mod.FaceLandmarker) break;
        } catch (e) {
          lastErr = e;
        }
      }
      if (!mod || !mod.FilesetResolver || !mod.FaceLandmarker) {
        throw lastErr || new Error('Failed to load MediaPipe Vision module');
      }
      const fileset = await mod.FilesetResolver.forVisionTasks(MP_WASM_URL);
      try {
        landmarker = await mod.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: 'GPU' },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFaceBlendshapes: true,
        });
      } catch (_) {
        // Fallback to CPU delegate when WebGL/GPU is unavailable
        landmarker = await mod.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: 'CPU' },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFaceBlendshapes: true,
        });
      }
      return landmarker;
    })().catch((e) => {
      landmarkerPromise = null;
      throw e;
    });
    return landmarkerPromise;
  }

  function computeHeadPoseRatios(landmarks) {
    if (!landmarks || landmarks.length <= 263) return null;
    const leftEye = landmarks[33];
    const rightEye = landmarks[263];
    const nose = landmarks[1];
    const forehead = landmarks[10];
    const chin = landmarks[152];
    const eyeSpan = Math.abs(rightEye.x - leftEye.x);
    const faceH = Math.abs(chin.y - forehead.y);
    if (eyeSpan < 1e-4 || faceH < 1e-4) return null;
    const eyeMidX = (leftEye.x + rightEye.x) * 0.5;
    const eyeMidY = (leftEye.y + rightEye.y) * 0.5;
    return [
      round((nose.x - eyeMidX) / eyeSpan, 4),
      round((nose.y - eyeMidY) / faceH, 4),
    ];
  }

  function extractBlendshapes(res) {
    const list = res && res.faceBlendshapes;
    if (!list || !list.length || !list[0].categories) return [null, null];
    const scores = {};
    for (const c of list[0].categories) {
      scores[c.categoryName] = c.score;
    }
    const browVals = ['browDownLeft', 'browDownRight'].filter((k) => k in scores).map((k) => scores[k]);
    const mouthVals = ['mouthPressLeft', 'mouthPressRight'].filter((k) => k in scores).map((k) => scores[k]);
    const brow = browVals.length ? round(browVals.reduce((a, b) => a + b, 0) / browVals.length, 3) : null;
    const mouth = mouthVals.length ? round(mouthVals.reduce((a, b) => a + b, 0) / mouthVals.length, 3) : null;
    return [brow, mouth];
  }

  function stepVision() {
    if (!wantVision || !visionStream || !visionVideo || !landmarker) return;
    if (visionVideo.readyState < 2) return;
    const nowSec = performance.now() / 1000.0;
    const tsMs = Math.max(lastVideoTime + 1, Math.floor(performance.now()));
    lastVideoTime = tsMs;
    try {
      const res = landmarker.detectForVideo(visionVideo, tsMs);
      let faceDetected = false;
      let looking = false;
      let yaw = null;
      let pitch = null;
      let brow = null;
      let mouth = null;

      if (res && res.faceLandmarks && res.faceLandmarks.length > 0) {
        faceDetected = true;
        const ratios = computeHeadPoseRatios(res.faceLandmarks[0]);
        if (ratios) {
          const [rawYaw, rawPitch] = ratios;
          if (calibrating) {
            calibYaws.push(rawYaw);
            calibPitches.push(rawPitch);
          }
          looking = Math.abs(rawYaw - yawCenter) < 0.30 && Math.abs(rawPitch - pitchCenter) < 0.18;
          yaw = round(rawYaw - yawCenter, 4);
          pitch = round(rawPitch - pitchCenter, 4);
        }
        [brow, mouth] = extractBlendshapes(res);
      }

      // Gaze-away streak accounting
      if (looking) {
        if (awaySince !== null) {
          const dur = Math.max(0.0, nowSec - awaySince);
          cumAwaySec = round(cumAwaySec + dur, 2);
          longestStreakSec = round(Math.max(longestStreakSec, dur), 2);
          awaySince = null;
          currentStreakCounted = false;
        }
      } else {
        if (awaySince === null) {
          awaySince = nowSec;
          currentStreakCounted = false;
        }
        const streak = round(Math.max(0.0, nowSec - awaySince), 2);
        if (!currentStreakCounted && streak >= visionCfg.minAwayStreakSec) {
          streakCount += 1;
          currentStreakCounted = true;
        }
        longestStreakSec = round(Math.max(longestStreakSec, streak), 2);
      }
      const curStreak = awaySince !== null ? round(Math.max(0.0, nowSec - awaySince), 2) : 0.0;
      const totalAway = round(cumAwaySec + curStreak, 2);

      // AU4 facial frustration accounting
      let cue = false;
      if (looking && brow !== null) {
        cue = (brow >= visionCfg.browFrustrationThreshold) ||
              (brow >= visionCfg.browFrustrationThreshold * 0.8 && (mouth || 0.0) >= 0.40);
      }
      let frustSec = 0.0;
      if (cue) {
        if (frustSince === null) frustSince = nowSec;
        frustSec = round(Math.max(0.0, nowSec - frustSince), 2);
      } else {
        frustSince = null;
      }

      visionSnap = {
        camera_ok: true,
        model_loaded: true,
        face_detected: faceDetected,
        looking_at_screen: looking,
        head_yaw: yaw,
        head_pitch: pitch,
        gaze_away_sec: totalAway,
        current_gaze_away_sec: curStreak,
        longest_gaze_away_sec: longestStreakSec,
        gaze_away_streak_count: streakCount,
        brow_down_score: brow,
        mouth_press_score: mouth,
        facial_frustration_sec: frustSec,
        facial_frustrated: frustSec >= visionCfg.browFrustrationSec,
        calibrated: calibrated,
        error: '',
      };
    } catch (e) {
      visionSnap = makeEmptyVision(String(e && e.message ? e.message : e).slice(0, 60));
    }
  }

  async function startVision() {
    wantVision = true;
    if (visionStream && visionLoopTimer) return;
    if (visionStarting) return;
    visionStarting = true;
    visionSnap = makeEmptyVision('Starting camera...');
    emitNow();

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Browser camera API requires HTTPS or localhost');
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 320 }, height: { ideal: 240 }, facingMode: 'user' },
        audio: false,
      });
      if (!wantVision) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      visionStream = stream;
      if (!visionVideo) {
        visionVideo = document.createElement('video');
        visionVideo.autoplay = true;
        visionVideo.playsInline = true;
        visionVideo.muted = true;
        visionVideo.style.cssText = 'position:fixed;width:1px;height:1px;opacity:0;pointer-events:none;left:-9999px;';
        document.body.appendChild(visionVideo);
      }
      visionVideo.srcObject = stream;
      await visionVideo.play().catch(() => {});

      visionSnap = makeEmptyVision('Loading face model...');
      visionSnap.camera_ok = true;
      emitNow();

      await ensureLandmarker();
      if (!wantVision) {
        stopVision();
        return;
      }
      if (visionLoopTimer) clearInterval(visionLoopTimer);
      visionLoopTimer = setInterval(stepVision, visionCfg.pollIntervalMs);
    } catch (err) {
      visionSnap = makeEmptyVision(formatMediaError(err, 'Camera'));
      stopVisionTracks();
      emitNow();
    } finally {
      visionStarting = false;
    }
  }

  function stopVisionTracks() {
    if (visionLoopTimer) {
      clearInterval(visionLoopTimer);
      visionLoopTimer = null;
    }
    if (visionStream) {
      visionStream.getTracks().forEach((t) => {
        try { t.stop(); } catch (_) {}
      });
      visionStream = null;
    }
    if (visionVideo) {
      visionVideo.srcObject = null;
    }
  }

  function stopVision() {
    wantVision = false;
    stopVisionTracks();
    visionSnap = makeEmptyVision('');
    emitNow();
  }

  function resetVision(resetCalib) {
    cumAwaySec = 0.0;
    awaySince = null;
    currentStreakCounted = false;
    longestStreakSec = 0.0;
    streakCount = 0;
    frustSince = null;
    if (resetCalib) {
      yawCenter = 0.0;
      pitchCenter = 0.22;
      calibrated = false;
      calibrating = false;
      calibYaws = [];
      calibPitches = [];
    }
    if (visionSnap.camera_ok && visionSnap.model_loaded) {
      visionSnap.gaze_away_sec = 0.0;
      visionSnap.current_gaze_away_sec = 0.0;
      visionSnap.longest_gaze_away_sec = 0.0;
      visionSnap.gaze_away_streak_count = 0;
      visionSnap.facial_frustration_sec = 0.0;
      visionSnap.facial_frustrated = false;
    }
    emitNow();
  }

  // ---- Audio state ----
  let wantAudio = false;
  let audioStarting = false;
  let audioStream = null;
  let audioCtx = null;
  let analyser = null;
  let audioBuf = null;
  let audioLoopTimer = null;

  let noiseFloor = 0.002;
  let speechBaseline = 0.015;
  let speechSec = 0.0;
  let silenceSec = 0.0;
  let exclStart = null;
  let sighStart = null;
  let lastBurstAt = -1e9;
  let burstActiveUntil = 0.0;
  let vocalBurstCount = 0;
  let lastBurstKind = '';
  let lastAudioSampleSec = null;

  let audioSnap = makeEmptyAudio('');

  function makeEmptyAudio(err) {
    return {
      mic_ok: false,
      speaking: false,
      rms_level: 0.0,
      peak_level: 0.0,
      noise_floor_rms: round(noiseFloor, 5),
      zcr: 0.0,
      speech_sec: 0.0,
      silence_sec: 0.0,
      vocal_frustration_burst: false,
      last_burst_kind: '',
      vocal_burst_count: 0,
      error: err || '',
    };
  }

  function unlockAudioCtx() {
    if (audioCtx && audioCtx.state === 'suspended') {
      audioCtx.resume().catch(() => {});
    }
  }
  document.addEventListener('pointerdown', unlockAudioCtx, { passive: true });
  document.addEventListener('keydown', unlockAudioCtx, { passive: true });

  function stepAudio() {
    if (!wantAudio || !analyser || !audioBuf) return;
    if (audioCtx && audioCtx.state === 'suspended') {
      audioCtx.resume().catch(() => {});
    }
    analyser.getFloatTimeDomainData(audioBuf);
    const n = audioBuf.length;
    if (n < 2) return;

    let sumSq = 0.0;
    let peak = 0.0;
    let crossings = 0;
    let prevNeg = audioBuf[0] < 0;
    for (let i = 0; i < n; i++) {
      const x = audioBuf[i];
      sumSq += x * x;
      const ax = Math.abs(x);
      if (ax > peak) peak = ax;
      if (i > 0) {
        const neg = x < 0;
        if (neg !== prevNeg) crossings++;
        prevNeg = neg;
      }
    }
    const rms = Math.sqrt(sumSq / n);
    const zcr = crossings / (n - 1);
    const crest = peak / Math.max(rms, 1e-6);

    const nowSec = performance.now() / 1000.0;
    const dt = lastAudioSampleSec !== null ? Math.min(0.5, Math.max(0.02, nowSec - lastAudioSampleSec)) : (audioCfg.blockDurationMs / 1000.0);
    lastAudioSampleSec = nowSec;

    const speechThresh = Math.max(audioCfg.speechRmsThreshold, noiseFloor * 2.2);
    const speaking = rms >= speechThresh;
    if (speaking) {
      speechSec += dt;
    } else {
      silenceSec += dt;
      noiseFloor = Math.min(0.015, Math.max(0.0005, noiseFloor * 0.96 + rms * 0.04));
    }

    // Track rolling normal-speech baseline (when speaking moderately and not breathy sigh)
    if (speaking && rms < audioCfg.exclamationRmsMin && zcr < audioCfg.sighZcrMin) {
      speechBaseline = Math.min(0.04, Math.max(0.008, speechBaseline * 0.94 + rms * 0.06));
    }

    // Detect loud exclamation ("WHAAAT!", "ugh!") while rejecting razor-sharp impulses/coughs
    const exclThresh = Math.max(audioCfg.exclamationRmsMin, noiseFloor * audioCfg.burstRatio, speechBaseline * 1.8);
    const isExclChunk = rms >= exclThresh && crest < 6.8;
    let triggered = false;
    if (isExclChunk) {
      if (exclStart === null) exclStart = nowSec;
      const dur = nowSec - exclStart;
      if (dur >= audioCfg.exclamationMinSec && dur <= audioCfg.burstMaxSec && (nowSec - lastBurstAt) >= audioCfg.cooldownSec) {
        vocalBurstCount += 1;
        lastBurstKind = 'exclamation';
        lastBurstAt = nowSec;
        burstActiveUntil = nowSec + 2.0;
        exclStart = null;
        triggered = true;
      }
    } else {
      exclStart = null;
    }

    // Detect breathy sigh (moderate RMS + elevated ZCR sustained >= 0.35s)
    const isSighChunk = !isExclChunk &&
      rms >= Math.max(audioCfg.sighRmsMin, noiseFloor * 1.8) &&
      rms <= audioCfg.sighRmsMax &&
      zcr >= audioCfg.sighZcrMin &&
      crest < 6.0;
    if (isSighChunk) {
      if (sighStart === null) sighStart = nowSec;
      const dur = nowSec - sighStart;
      if (dur >= audioCfg.sighMinSec && dur <= audioCfg.burstMaxSec && (nowSec - lastBurstAt) >= audioCfg.cooldownSec) {
        vocalBurstCount += 1;
        lastBurstKind = 'sigh';
        lastBurstAt = nowSec;
        burstActiveUntil = nowSec + 2.0;
        sighStart = null;
        triggered = true;
      }
    } else {
      sighStart = null;
    }

    audioSnap = {
      mic_ok: true,
      speaking: speaking,
      rms_level: round(rms, 5),
      peak_level: round(peak, 5),
      noise_floor_rms: round(noiseFloor, 5),
      zcr: round(zcr, 4),
      speech_sec: round(speechSec, 2),
      silence_sec: round(silenceSec, 2),
      vocal_frustration_burst: nowSec <= burstActiveUntil,
      last_burst_kind: lastBurstKind,
      vocal_burst_count: vocalBurstCount,
      error: '',
    };

    if (triggered) {
      emitNow();
    }
  }

  async function startAudio() {
    wantAudio = true;
    if (audioStream && audioLoopTimer) return;
    if (audioStarting) return;
    audioStarting = true;
    audioSnap = makeEmptyAudio('Starting mic...');
    emitNow();

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Browser mic API requires HTTPS or localhost');
      }
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
          video: false,
        });
      } catch (_) {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      }
      if (!wantAudio) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      audioStream = stream;
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      const src = audioCtx.createMediaStreamSource(stream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      src.connect(analyser);
      audioBuf = new Float32Array(analyser.fftSize);
      lastAudioSampleSec = performance.now() / 1000.0;
      if (audioCtx.state === 'suspended') {
        audioCtx.resume().catch(() => {});
      }
      if (audioLoopTimer) clearInterval(audioLoopTimer);
      audioLoopTimer = setInterval(stepAudio, audioCfg.blockDurationMs);
    } catch (err) {
      audioSnap = makeEmptyAudio(formatMediaError(err, 'Mic'));
      stopAudioTracks();
      emitNow();
    } finally {
      audioStarting = false;
    }
  }

  function stopAudioTracks() {
    if (audioLoopTimer) {
      clearInterval(audioLoopTimer);
      audioLoopTimer = null;
    }
    if (audioStream) {
      audioStream.getTracks().forEach((t) => {
        try { t.stop(); } catch (_) {}
      });
      audioStream = null;
    }
    if (audioCtx) {
      try { audioCtx.close(); } catch (_) {}
      audioCtx = null;
    }
    analyser = null;
    audioBuf = null;
    lastAudioSampleSec = null;
  }

  function stopAudio() {
    wantAudio = false;
    stopAudioTracks();
    audioSnap = makeEmptyAudio('');
    emitNow();
  }

  function resetAudio() {
    speechSec = 0.0;
    silenceSec = 0.0;
    exclStart = null;
    sighStart = null;
    burstActiveUntil = 0.0;
    vocalBurstCount = 0;
    lastBurstKind = '';
    if (audioSnap.mic_ok) {
      audioSnap.speech_sec = 0.0;
      audioSnap.silence_sec = 0.0;
      audioSnap.vocal_frustration_burst = false;
      audioSnap.last_burst_kind = '';
      audioSnap.vocal_burst_count = 0;
    }
    emitNow();
  }

  // ---- NiceGUI event bridge ----
  function emitNow() {
    if (!eventName || typeof emitEvent !== 'function') return;
    try {
      emitEvent(eventName, {
        vision: wantVision ? visionSnap : null,
        audio: wantAudio ? audioSnap : null,
      });
    } catch (_) {}
  }

  function ensureEmitLoop() {
    if (emitTimer) return;
    emitTimer = setInterval(() => {
      if (wantVision || wantAudio) emitNow();
    }, 500);
  }

  window.EmpathySensors = {
    configure(opts) {
      opts = opts || {};
      if (opts.eventName) eventName = opts.eventName;
      if (opts.visionCfg) visionCfg = Object.assign({}, visionCfg, opts.visionCfg);
      if (opts.audioCfg) audioCfg = Object.assign({}, audioCfg, opts.audioCfg);
      ensureEmitLoop();
      if (opts.useVision) startVision(); else stopVision();
      if (opts.useAudio) startAudio(); else stopAudio();
    },
    setVision(enabled) {
      ensureEmitLoop();
      if (enabled) startVision(); else stopVision();
    },
    setAudio(enabled) {
      ensureEmitLoop();
      if (enabled) startAudio(); else stopAudio();
    },
    resetTask() {
      resetVision(false);
      resetAudio();
    },
    beginCalibration() {
      calibrating = true;
      calibYaws = [];
      calibPitches = [];
    },
    finishCalibration() {
      calibrating = false;
      if (calibYaws.length >= 3) {
        yawCenter = round(median(calibYaws), 4);
        pitchCenter = round(median(calibPitches), 4);
        calibrated = true;
        visionSnap.calibrated = true;
        emitNow();
        return true;
      }
      return false;
    },
    stopAll() {
      stopVision();
      stopAudio();
    },
    inIframe() {
      return inCrossOriginIframe();
    },
  };
})();
