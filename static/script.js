function resetFrameDots(totalFrames) {
    for (let i = 1; i <= totalFrames; i++) {
        const dot = document.getElementById(`fdot-${i}`);
        if (!dot) continue;
        dot.classList.remove('filled');
        dot.style.background = '';
        dot.style.boxShadow = '';
    }
}

function setScanIdle(scanBtn, frameDots, webcamRing, scanGuides, totalFrames) {
    webcamRing?.classList.remove('scanning', 'success', 'error');
    scanGuides?.classList.remove('success', 'error');
    if (scanBtn) {
        scanBtn.disabled = false;
        scanBtn.style.background = '';
        scanBtn.style.boxShadow = '';
        scanBtn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg> Try Again';
    }
    resetFrameDots(totalFrames);
    if (frameDots) frameDots.style.display = 'none';
}

document.addEventListener('DOMContentLoaded', () => {
    const pendingUserInput = document.getElementById('pending_user_input');
    const video = document.getElementById('webcam');
    const canvas = document.getElementById('canvas');
    const scanBtn = document.getElementById('scan-btn');
    const statusText = document.getElementById('status-text');
    const verifyForm = document.getElementById('verify-form');
    const sessionIdInput = document.getElementById('session_id_input');
    const webcamRing = document.getElementById('webcam-ring');
    const scanGuides = document.getElementById('scan-guides');
    const scanBeam = document.getElementById('scan-beam');
    const frameDots = document.getElementById('frame-dots');

    if (!pendingUserInput || !video || !canvas || !scanBtn || !statusText || !verifyForm || !sessionIdInput) {
        return;
    }

    const totalFrames = 3;
    const frameIntervalMs = 220;
    const requestTimeoutMs = 15000;

    async function verifyFrameWithTimeout(imageData) {
        const controller = new AbortController();
        const timeoutId = window.setTimeout(() => controller.abort(), requestTimeoutMs);

        try {
            const response = await fetch('/verify_face', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    image: imageData,
                    username: pendingUserInput.value
                }),
                signal: controller.signal
            });

            let payload;
            try {
                payload = await response.json();
            } catch {
                payload = { status: 'error', message: 'Server returned an unreadable response.' };
            }

            if (!response.ok && !payload.message) {
                payload.message = `Server error (${response.status})`;
            }
            return payload;
        } catch (error) {
            if (error.name === 'AbortError') {
                return { status: 'retry', message: 'Verification timed out. Trying the next frame.' };
            }
            return { status: 'error', message: 'Network error while contacting the server.' };
        } finally {
            window.clearTimeout(timeoutId);
        }
    }

    window.startMultiFrameScan = async function startMultiFrameScanOverride() {
        if (!video.videoWidth || !video.videoHeight) {
            statusText.innerText = 'Camera is still warming up. Please wait a moment.';
            statusText.className = 'status-text error';
            return;
        }

        scanBtn.disabled = true;
        scanBtn.innerHTML = '<span class="spinner"></span> Scanning...';
        if (frameDots) frameDots.style.display = 'flex';
        webcamRing?.classList.remove('success', 'error');
        scanGuides?.classList.remove('success', 'error');
        webcamRing?.classList.add('scanning');
        scanBeam?.classList.add('active');
        statusText.innerText = 'Analyzing...';
        statusText.className = 'status-text scanning';

        let lastMessage = 'Hold still and look straight into the camera.';
        let successCount = 0;
        let lastSuccess = null;

        for (let i = 0; i < totalFrames; i++) {
            statusText.innerText = `Analyzing - frame ${i + 1} of ${totalFrames}`;

            const imageData = typeof window.captureFrame === 'function' ? window.captureFrame() : null;
            if (!imageData) {
                lastMessage = 'Could not capture a camera frame.';
                break;
            }

            const result = await verifyFrameWithTimeout(imageData);
            const dot = document.getElementById(`fdot-${i + 1}`);

            if (result.status === 'success') {
                successCount += 1;
                lastSuccess = result;
                if (dot) {
                    dot.classList.add('filled');
                    dot.style.background = '';
                    dot.style.boxShadow = '';
                }
                statusText.innerText = `Frame ${i + 1} passed (${successCount}/${totalFrames})`;
                statusText.className = 'status-text success';

                if (successCount >= 2 && lastSuccess?.session_id) {
                    scanBeam?.classList.remove('active');
                    webcamRing?.classList.remove('scanning');
                    webcamRing?.classList.add('success');
                    scanGuides?.classList.add('success');
                    statusText.innerHTML = `Verified (${successCount}/${totalFrames} frames). Redirecting...`;
                    statusText.className = 'status-text success';
                    scanBtn.innerHTML = 'Identity Confirmed';
                    scanBtn.style.background = 'var(--accent-green)';
                    scanBtn.style.boxShadow = 'var(--shadow-glow-green)';

                    window.setTimeout(() => {
                        sessionIdInput.value = lastSuccess.session_id;
                        verifyForm.submit();
                    }, 700);
                    return;
                }
            } else {
                lastMessage = result.message || 'Verification did not pass.';
                if (dot) {
                    if (result.status === 'retry') {
                        dot.style.background = 'rgba(255, 214, 10, 0.7)';
                        dot.style.boxShadow = '0 0 8px rgba(255, 214, 10, 0.35)';
                    } else {
                        dot.style.background = 'var(--accent-red)';
                        dot.style.boxShadow = '0 0 8px rgba(255, 69, 58, 0.4)';
                    }
                }
            }

            if (i < totalFrames - 1) {
                await new Promise(resolve => window.setTimeout(resolve, frameIntervalMs));
            }
        }

        if (successCount >= 2 && lastSuccess?.session_id) {
            scanBeam?.classList.remove('active');
            webcamRing?.classList.remove('scanning');
            webcamRing?.classList.add('success');
            scanGuides?.classList.add('success');
            statusText.innerHTML = `Verified (${successCount}/${totalFrames} frames). Redirecting...`;
            statusText.className = 'status-text success';
            scanBtn.innerHTML = 'Identity Confirmed';
            scanBtn.style.background = 'var(--accent-green)';
            scanBtn.style.boxShadow = 'var(--shadow-glow-green)';

            window.setTimeout(() => {
                sessionIdInput.value = lastSuccess.session_id;
                verifyForm.submit();
            }, 700);
            return;
        }

        scanBeam?.classList.remove('active');
        webcamRing?.classList.remove('scanning');
        webcamRing?.classList.add('error');
        scanGuides?.classList.add('error');
        statusText.innerHTML = `Verification did not pass.<br><span style="font-size: 0.85rem; opacity: 0.78;">${lastMessage}</span>`;
        statusText.className = 'status-text error';

        window.setTimeout(() => {
            setScanIdle(scanBtn, frameDots, webcamRing, scanGuides, totalFrames);
        }, 1800);
    };
});
