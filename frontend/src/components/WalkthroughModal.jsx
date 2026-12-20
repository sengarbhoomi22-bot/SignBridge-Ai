import React, { useState, useEffect, useRef } from 'react';
import { X, Camera, Volume2 } from 'lucide-react';
import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';
import { CONTEXT_SAMPLES } from '../utils/constants';

const POSE_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8],
  [9, 10], [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21],
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [11, 23], [12, 24],
  [23, 24], [23, 25], [25, 27], [27, 29], [27, 31], [24, 26], [26, 28],
  [28, 30], [28, 32],
];
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

export default function WalkthroughModal({
  isOpen,
  onClose,
  initialDomain = 'Everyday Conversations',
}) {
  const [domain, setDomain] = useState(initialDomain);
  const [selectedLang, setSelectedLang] = useState('en-IN');
  const [sentence, setSentence] = useState('');
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraStatus, setCameraStatus] = useState(
    'Camera is off. Permission is requested only when you click Start.'
  );
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [speechStatus, setSpeechStatus] = useState(
    'Speech plays only after clicking Confirm & Speak.'
  );
  const [landmarkStatus, setLandmarkStatus] = useState({
    hands: 0,
    pose: false,
    processing: 'Idle',
    fps: 0,
  });

  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const streamRef = useRef(null);
  const cameraRequestRef = useRef(0);
  const landmarkerRef = useRef(null);
  const animationFrameRef = useRef(null);
  const modalContentRef = useRef(null);

  // Sync initialDomain when modal opens
  useEffect(() => {
    if (isOpen) {
      const targetDomain = CONTEXT_SAMPLES[initialDomain]
        ? initialDomain
        : 'Everyday Conversations';
      setDomain(targetDomain);
      setSentence(CONTEXT_SAMPLES[targetDomain][selectedLang] || '');
      setSpeechStatus('Speech plays only after clicking Confirm & Speak.');
    }
  }, [isOpen, initialDomain]);

  // Update sample sentence when domain or language changes, unless user typed custom text
  const handleDomainChange = (e) => {
    const newDomain = e.target.value;
    setDomain(newDomain);
    if (CONTEXT_SAMPLES[newDomain]) {
      setSentence(CONTEXT_SAMPLES[newDomain][selectedLang]);
    }
  };

  const handleLangSelect = (langCode) => {
    setSelectedLang(langCode);
    if (CONTEXT_SAMPLES[domain]) {
      setSentence(CONTEXT_SAMPLES[domain][langCode]);
    }
  };

  // Safe camera cleanup helper
  const stopCameraStream = () => {
    cameraRequestRef.current += 1;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch (e) {
          console.warn('Error stopping track:', e);
        }
      });
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setCameraStatus('Camera stopped. No raw video was saved.');
  };

  // Toggle camera
  const handleToggleCamera = async () => {
    if (cameraActive) {
      stopCameraStream();
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraStatus('Camera API is not supported in this browser environment.');
      return;
    }

    try {
      const requestId = ++cameraRequestRef.current;
      setCameraStatus('Requesting on-demand camera permission...');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user' },
        audio: false,
      });
      if (cameraRequestRef.current !== requestId) {
        stream.getTracks().forEach((track) => track.stop());
        console.info('[camera] Permission completed after camera request was cancelled.');
        return;
      }
      const videoTracks = stream.getVideoTracks();
      const activeVideoTracks = videoTracks.filter((track) => track.readyState === 'live');
      console.info('[camera] getUserMedia resolved', {
        videoTracks: videoTracks.length,
        activeVideoTracks: activeVideoTracks.length,
      });
      if (activeVideoTracks.length === 0) {
        stream.getTracks().forEach((track) => track.stop());
        throw new Error('No active video track was returned.');
      }
      streamRef.current = stream;
      setCameraActive(true);
      setCameraStatus('Camera active for framing check. Not stored.');
    } catch (err) {
      console.warn('[camera] Camera access denied or unavailable:', err);
      setCameraActive(false);
      setCameraStatus('Camera permission denied or camera unavailable.');
    }
  };

  useEffect(() => {
    if (!cameraActive) {
      return undefined;
    }

    const video = videoRef.current;
    const stream = streamRef.current;
    if (!video || !stream) {
      console.warn('[camera] Preview element or MediaStream unavailable after activation.', {
        videoMounted: Boolean(video),
        streamAvailable: Boolean(stream),
      });
      return undefined;
    }

    const handleLoadedMetadata = () => {
      console.info('[camera] Video metadata loaded', {
        videoWidth: video.videoWidth,
        videoHeight: video.videoHeight,
        readyState: video.readyState,
      });
    };
    video.addEventListener('loadedmetadata', handleLoadedMetadata);
    video.srcObject = stream;

    const playPromise = video.play();
    if (playPromise && typeof playPromise.catch === 'function') {
      playPromise
        .then(() => {
          console.info('[camera] video.play() succeeded', {
            paused: video.paused,
            readyState: video.readyState,
            videoWidth: video.videoWidth,
            videoHeight: video.videoHeight,
          });
        })
        .catch((err) => {
          console.warn('[camera] video.play() failed:', err);
          setCameraStatus('Camera stream connected, but video playback was blocked.');
        });
    }

    let cancelled = false;
    const initializeAndProcess = async () => {
      setLandmarkStatus((current) => ({ ...current, processing: 'Loading models' }));
      try {
        const vision = await FilesetResolver.forVisionTasks('/mediapipe-wasm');
        if (cancelled) return;
        const [handLandmarker, poseLandmarker] = await Promise.all([
          HandLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: '/models/hand_landmarker.task' },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          }),
          PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: '/models/pose_landmarker_lite.task' },
            runningMode: 'VIDEO',
            numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
            outputSegmentationMasks: false,
          }),
        ]);
        if (cancelled) {
          handLandmarker.close();
          poseLandmarker.close();
          return;
        }
        landmarkerRef.current = { handLandmarker, poseLandmarker };
        setLandmarkStatus((current) => ({ ...current, processing: 'Processing' }));

        let timestamp = 0;
        let lastProcessTime = 0;
        let fpsWindowStart = performance.now();
        let processedFrames = 0;

        const drawConnections = (ctx, points, connections, color) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          for (const connection of connections || []) {
            const [startIndex, endIndex] = Array.isArray(connection)
              ? connection
              : [connection.start, connection.end];
            const start = points[startIndex];
            const end = points[endIndex];
            if (!start || !end) continue;
            ctx.beginPath();
            ctx.moveTo(start.x, start.y);
            ctx.lineTo(end.x, end.y);
            ctx.stroke();
          }
        };

        const processFrame = (now) => {
          if (cancelled) return;
          animationFrameRef.current = requestAnimationFrame(processFrame);
          if (now - lastProcessTime < 66 || video.readyState < 2) return;
          lastProcessTime = now;
          timestamp += 66;

          let handResult;
          let poseResult;
          try {
            handResult = landmarkerRef.current.handLandmarker.detectForVideo(video, timestamp);
            poseResult = landmarkerRef.current.poseLandmarker.detectForVideo(video, timestamp);
          } catch (err) {
            console.warn('[landmarks] MediaPipe frame processing failed:', err);
            setLandmarkStatus((current) => ({ ...current, processing: 'Frame error' }));
            return;
          }

          const canvas = overlayRef.current;
          if (!canvas) return;
          const rect = canvas.getBoundingClientRect();
          const dpr = window.devicePixelRatio || 1;
          if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
            canvas.width = Math.round(rect.width * dpr);
            canvas.height = Math.round(rect.height * dpr);
          }
          const ctx = canvas.getContext('2d');
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, rect.width, rect.height);

          const sourceWidth = video.videoWidth || rect.width;
          const sourceHeight = video.videoHeight || rect.height;
          const scale = Math.max(rect.width / sourceWidth, rect.height / sourceHeight);
          const renderedWidth = sourceWidth * scale;
          const renderedHeight = sourceHeight * scale;
          const offsetX = (rect.width - renderedWidth) / 2;
          const offsetY = (rect.height - renderedHeight) / 2;
          const toCanvas = (landmark) => ({
            x: offsetX + landmark.x * renderedWidth,
            y: offsetY + landmark.y * renderedHeight,
          });

          const hands = handResult?.landmarks || [];
          const handedness = handResult?.handedness || [];
          for (const hand of hands) {
            const points = hand.map(toCanvas);
            const connections = HandLandmarker.HAND_CONNECTIONS?.length
              ? HandLandmarker.HAND_CONNECTIONS
              : HAND_CONNECTIONS;
            drawConnections(ctx, points, connections, 'rgba(250, 191, 36, 0.9)');
            ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
            for (const point of points) {
              ctx.beginPath();
              ctx.arc(point.x, point.y, 3, 0, Math.PI * 2);
              ctx.fill();
            }
          }

          const poses = poseResult?.landmarks || [];
          for (const pose of poses) {
            const points = pose.map(toCanvas);
            drawConnections(ctx, points, POSE_CONNECTIONS, 'rgba(76, 201, 240, 0.85)');
            ctx.fillStyle = 'rgba(76, 201, 240, 0.95)';
            for (const [index, landmark] of pose.entries()) {
              if ((landmark.visibility ?? 1) < 0.5) continue;
              const point = points[index];
              ctx.beginPath();
              ctx.arc(point.x, point.y, 2.5, 0, Math.PI * 2);
              ctx.fill();
            }
          }

          processedFrames += 1;
          if (now - fpsWindowStart >= 1000) {
            const fps = processedFrames * 1000 / (now - fpsWindowStart);
            console.info('[landmarks] structured diagnostic', {
              timestamp,
              hands: hands.map((landmarks, handIndex) => ({
                handIndex,
                landmarkCount: landmarks.length,
                handedness: (handedness[handIndex] || []).map((category) => ({
                  categoryName: category.categoryName,
                  score: category.score,
                })),
                landmarks: landmarks.map((landmark, landmarkIndex) => ({
                  landmarkIndex,
                  x: landmark.x,
                  y: landmark.y,
                  z: landmark.z,
                  visibility: landmark.visibility,
                  presence: landmark.presence,
                  finiteCoordinates:
                    Number.isFinite(landmark.x)
                    && Number.isFinite(landmark.y)
                    && Number.isFinite(landmark.z),
                })),
              })),
              poses: poses.map((landmarks, poseIndex) => ({
                poseIndex,
                landmarkCount: landmarks.length,
                landmarks: landmarks.map((landmark, landmarkIndex) => ({
                  landmarkIndex,
                  x: landmark.x,
                  y: landmark.y,
                  z: landmark.z,
                  visibility: landmark.visibility,
                  presence: landmark.presence,
                  finiteCoordinates:
                    Number.isFinite(landmark.x)
                    && Number.isFinite(landmark.y)
                    && Number.isFinite(landmark.z),
                })),
              })),
              missingHands: hands.length === 0,
              missingPose: poses.length === 0,
            });
            setLandmarkStatus({
              hands: hands.length,
              pose: poses.length > 0,
              processing: 'Processing',
              fps: Math.round(fps * 10) / 10,
            });
            fpsWindowStart = now;
            processedFrames = 0;
          } else {
            setLandmarkStatus((current) => ({
              ...current,
              hands: hands.length,
              pose: poses.length > 0,
            }));
          }
        };

        animationFrameRef.current = requestAnimationFrame(processFrame);
      } catch (err) {
        console.warn('[landmarks] MediaPipe initialization failed:', err);
        setLandmarkStatus((current) => ({ ...current, processing: 'Unavailable' }));
      }
    };

    initializeAndProcess();

    return () => {
      cancelled = true;
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
      if (landmarkerRef.current) {
        landmarkerRef.current.handLandmarker.close();
        landmarkerRef.current.poseLandmarker.close();
        landmarkerRef.current = null;
      }
      video.removeEventListener('loadedmetadata', handleLoadedMetadata);
      if (video.srcObject === stream) {
        video.srcObject = null;
      }
      setLandmarkStatus({ hands: 0, pose: false, processing: 'Idle', fps: 0 });
    };
  }, [cameraActive]);

  // Stop camera stream & speech synthesis on modal close or unmount
  const handleModalClose = () => {
    stopCameraStream();
    if (window.speechSynthesis) {
      window.speechSynthesis.cancel();
    }
    setIsSpeaking(false);
    onClose();
  };

  // Close on Escape key
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape' && isOpen) {
        handleModalClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen]);

  // Clean up on component unmount
  useEffect(() => {
    return () => {
      stopCameraStream();
      if (window.speechSynthesis) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  // Speech synthesis handling
  const handleSpeak = () => {
    const textToSpeak = sentence.trim();
    if (!textToSpeak) {
      setSpeechStatus('Please review or enter a sentence before playback.');
      return;
    }

    if (!('speechSynthesis' in window)) {
      setSpeechStatus('Browser SpeechSynthesis is unavailable in this environment.');
      return;
    }

    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(textToSpeak);
    utterance.lang = selectedLang;
    utterance.rate = 0.96;

    // Voice matching preference
    const voices = window.speechSynthesis.getVoices();
    const targetLangPrefix = selectedLang.toLowerCase().split('-')[0];
    const matchedVoice = voices.find((v) =>
      v.lang.toLowerCase().replace('_', '-').startsWith(targetLangPrefix)
    );
    if (matchedVoice) {
      utterance.voice = matchedVoice;
    }

    utterance.onstart = () => {
      setIsSpeaking(true);
      setSpeechStatus(
        `Speaking confirmed ${selectedLang === 'hi-IN' ? 'Hindi' : 'English'} output...`
      );
    };

    utterance.onend = () => {
      setIsSpeaking(false);
      setSpeechStatus('Playback complete. Edit and replay anytime.');
    };

    utterance.onerror = (e) => {
      setIsSpeaking(false);
      console.warn('Speech synthesis event:', e);
      setSpeechStatus('Speech synthesis finished or voice unavailable.');
    };

    window.speechSynthesis.speak(utterance);
  };

  if (!isOpen) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="wt-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) handleModalClose();
      }}
      className="fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-6 bg-midnight/65 backdrop-blur-sm"
    >
      <div
        ref={modalContentRef}
        className="relative w-full max-w-2xl rounded-[2.25rem] bg-ivory border border-subtleborder p-6 sm:p-9 shadow-editorialLg max-h-[92vh] overflow-y-auto"
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-4 pb-5 border-b border-subtleborder">
          <div>
            <span className="inline-flex items-center gap-2 rounded-full bg-amber/35 border border-subtleborder px-3.5 py-1 font-mono text-[11px] font-semibold uppercase tracking-wider text-midnight">
              UI Walkthrough Preview (Not Live AI Inference)
            </span>
            <h2 id="wt-modal-title" className="mt-3 font-serif font-semibold text-2xl sm:text-3xl text-midnight">
              SignBridge AI Interactive Flow
            </h2>
          </div>
          <button
            type="button"
            onClick={handleModalClose}
            aria-label="Close Prototype Walkthrough"
            className="rounded-full border border-subtleborder bg-white p-2.5 text-midnight hover:bg-coral hover:text-ivory transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Honest Scope Notice */}
        <p className="mt-4 text-xs sm:text-sm leading-relaxed text-midnight/85 bg-white border border-subtleborder rounded-2xl p-4">
          <strong>Honest Scope Notice:</strong> No live ML model backend is connected in this landing page preview, so automated sign prediction is not simulated. You can test domain selection, on-demand camera permission framing, sentence editing, and real browser speech synthesis in English or Hindi after confirmation.
        </p>

        <div className="mt-6 space-y-5">
          {/* 1. Domain Context */}
          <div>
            <label
              htmlFor="wt-domain-select"
              className="block font-mono text-xs font-semibold uppercase tracking-wider text-midnight/75 mb-2"
            >
              1. Communication Context
            </label>
            <select
              id="wt-domain-select"
              value={domain}
              onChange={handleDomainChange}
              className="w-full rounded-2xl bg-white border border-subtleborder px-4 py-3 text-sm font-semibold text-midnight focus:outline-none focus:border-coral"
            >
              <option value="Everyday Conversations">Everyday Conversations</option>
              <option value="Education">Education</option>
              <option value="Healthcare">Healthcare</option>
              <option value="Banking">Banking</option>
              <option value="Workplaces">Workplaces</option>
              <option value="Travel">Travel</option>
              <option value="Government & Public Services">Government &amp; Public Services</option>
            </select>
          </div>

          {/* 2. On-Demand Camera Framing Preview */}
          <div className="rounded-2xl bg-white border border-subtleborder p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <span className="font-mono text-xs font-semibold uppercase tracking-wider text-midnight">
                  2. Camera Permission &amp; Framing Guide
                </span>
                <p className="text-xs text-midnight/70 mt-0.5">{cameraStatus}</p>
              </div>
              <button
                type="button"
                onClick={handleToggleCamera}
                className="inline-flex items-center gap-2 rounded-full bg-slatecobalt text-ivory px-4 py-2 text-xs font-semibold uppercase tracking-wider hover:bg-coral transition-colors"
              >
                <Camera className="w-3.5 h-3.5" />
                <span>{cameraActive ? 'Stop Camera' : 'Start Camera Preview'}</span>
              </button>
            </div>

            {cameraActive && (
              <div className="mt-4 relative rounded-2xl overflow-hidden bg-midnight aspect-video flex items-center justify-center">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className="relative z-0 w-full h-full object-cover scale-x-[-1]"
                />
                <canvas
                  ref={overlayRef}
                  aria-hidden="true"
                  className="pointer-events-none absolute inset-0 z-[5] h-full w-full scale-x-[-1]"
                />
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute inset-4 z-10 rounded-xl border border-dashed border-amber flex items-end justify-center pb-2.5"
                >
                  <span className="rounded-full bg-midnight/85 px-3 py-1 font-mono text-[10px] text-amber">
                    Keep hands &amp; upper posture inside framing guide
                  </span>
                </div>
                <span className="absolute z-10 top-3 left-3 inline-flex items-center gap-1.5 rounded-full bg-coral px-3 py-1 font-mono text-[10px] font-semibold text-ivory">
                  <span className="h-2 w-2 rounded-full bg-amber animate-ping" />
                  LIVE PREVIEW · NOT STORED
                </span>
                <div className="absolute z-20 bottom-3 left-3 rounded-xl bg-midnight/85 px-3 py-2 font-mono text-[10px] text-ivory">
                  <div>Hands: {landmarkStatus.hands > 0 ? 'detected' : 'none'} ({landmarkStatus.hands})</div>
                  <div>Pose: {landmarkStatus.pose ? 'detected' : 'none'}</div>
                  <div>Status: {landmarkStatus.processing}{landmarkStatus.processing === 'Processing' ? ` · ${landmarkStatus.fps} FPS` : ''}</div>
                </div>
              </div>
            )}
          </div>

          {/* 3. Review & Edit Sentence + Confirmed Speech */}
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <label
                htmlFor="wt-sentence"
                className="font-mono text-xs font-semibold uppercase tracking-wider text-midnight/75"
              >
                3. Review &amp; Edit Sentence Before Speech
              </label>
              <div className="inline-flex rounded-full bg-white border border-subtleborder p-0.5 text-xs font-semibold">
                <button
                  type="button"
                  onClick={() => handleLangSelect('en-IN')}
                  className={`rounded-full px-3.5 py-1 transition-all ${
                    selectedLang === 'en-IN'
                      ? 'bg-coral text-ivory'
                      : 'text-midnight hover:text-coral'
                  }`}
                >
                  English
                </button>
                <button
                  type="button"
                  onClick={() => handleLangSelect('hi-IN')}
                  className={`rounded-full px-3.5 py-1 transition-all ${
                    selectedLang === 'hi-IN'
                      ? 'bg-coral text-ivory'
                      : 'text-midnight hover:text-coral'
                  }`}
                >
                  हिन्दी (Hindi)
                </button>
              </div>
            </div>

            <textarea
              id="wt-sentence"
              rows={2}
              value={sentence}
              onChange={(e) => setSentence(e.target.value)}
              className="w-full rounded-2xl bg-white border border-subtleborder p-3.5 text-sm sm:text-base text-midnight leading-relaxed focus:outline-none focus:border-coral"
            />

            {/* Visual Acoustic Bar Feedback during Speech */}
            {isSpeaking && (
              <div className="mt-3 rounded-xl bg-white border border-subtleborder px-4 py-2.5 flex items-center justify-between">
                <span className="font-mono text-[11px] font-semibold text-coral">
                  Synthesizing Confirmed Speech...
                </span>
                <div className="flex items-center gap-1 h-4">
                  <span className="w-1 h-full bg-coral rounded-full svg-wave-bar" />
                  <span
                    className="w-1 h-full bg-amber rounded-full svg-wave-bar"
                    style={{ animationDelay: '0.2s' }}
                  />
                  <span
                    className="w-1 h-full bg-slatecobalt rounded-full svg-wave-bar"
                    style={{ animationDelay: '0.4s' }}
                  />
                  <span
                    className="w-1 h-full bg-midnight rounded-full svg-wave-bar"
                    style={{ animationDelay: '0.6s' }}
                  />
                </div>
              </div>
            )}

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
              <span className="text-xs text-midnight/75">{speechStatus}</span>
              <button
                type="button"
                onClick={handleSpeak}
                className="inline-flex items-center gap-2 rounded-full bg-coral px-5 py-2.5 text-xs sm:text-sm font-semibold uppercase tracking-wider text-ivory shadow-sm hover:bg-midnight transition-colors"
              >
                <Volume2 className="w-4 h-4" />
                <span>Confirm &amp; Speak</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
