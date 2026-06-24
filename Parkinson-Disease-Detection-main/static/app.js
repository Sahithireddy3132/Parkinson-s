// Global variables
let keystrokes = [];
let startTime = null;
let timerInterval = null;
let isRecording = false;
const API_BASE = '/api';
let userData = null; // Store registered user data

// Daily check-in answers — set once per session before the typing test
let dailyContext = {
    medication_taken: null,
    stress_level: null,
    anger_level: null,
    fatigue: null
};

// DOM elements
const typingBox = document.getElementById('typingBox');
const targetText = document.getElementById('targetText');
const startBtn = document.getElementById('startBtn');
const resetBtn = document.getElementById('resetBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const charCount = document.getElementById('charCount');
const timer = document.getElementById('timer');
const statusMessage = document.getElementById('statusMessage');
const resultsSection = document.getElementById('resultsSection');
const metricsGrid = document.getElementById('metricsGrid');
const predictionLabel = document.getElementById('predictionLabel');
const predictionValue = document.getElementById('predictionValue');
const confidenceBadge = document.getElementById('confidenceBadge');
const barControl = document.getElementById('barControl');
const barParkinsons = document.getElementById('barParkinsons');
const valueControl = document.getElementById('valueControl');
const valueParkinsons = document.getElementById('valueParkinsons');

// Check API health on page load
window.addEventListener('DOMContentLoaded', () => {
    // Initialize modals - hide both initially, then check auth status
    const authModal = document.getElementById('authModal');
    const registrationModal = document.getElementById('registrationModal');
    authModal.classList.remove('active');
    registrationModal.classList.remove('active');

    // Then check authentication status which will show the appropriate modal
    checkHealth();
    checkAuthStatus();
    setupAuthForms();
    setupRegistrationForm();
    setupDailyCheckinForm();
    setupLogoutButton();
    setupMultiRiskDashboard();
});

// Setup logout button
function setupLogoutButton() {
    const logoutBtn = document.getElementById('logoutBtn');
    logoutBtn.addEventListener('click', async () => {
        try {
            const response = await fetch(`${API_BASE}/logout`, {
                method: 'POST',
                credentials: 'include'
            });

            if (response.ok) {
                // Hide user info
                hideUserInfo();

                // Show auth modal
                const authModal = document.getElementById('authModal');
                const registrationModal = document.getElementById('registrationModal');
                authModal.classList.add('active');
                registrationModal.classList.remove('active');

                // Reset to login tab
                switchAuthTab('login');
            }
        } catch (error) {
            console.error('Logout error:', error);
            alert('Logout failed: ' + error.message);
        }
    });
}

// Switch between login and signup tabs
function switchAuthTab(tab) {
    const loginTab = document.getElementById('loginTab');
    const signupTab = document.getElementById('signupTab');
    const loginForm = document.getElementById('loginForm');
    const signupForm = document.getElementById('signupForm');

    if (tab === 'login') {
        loginTab.classList.add('active');
        signupTab.classList.remove('active');
        loginForm.classList.add('active');
        signupForm.classList.remove('active');
    } else {
        signupTab.classList.add('active');
        loginTab.classList.remove('active');
        signupForm.classList.add('active');
        loginForm.classList.remove('active');
    }
}

// Display user info in the header
async function displayUserInfo() {
    const userInfo = document.getElementById('userInfo');
    const userName = document.getElementById('userName');
    const userEmail = document.getElementById('userEmail');
    const userAvatar = document.getElementById('userAvatar');

    try {
        const response = await fetch(`${API_BASE}/my-profile`, {
            credentials: 'include'
        });

        if (response.ok) {
            const data = await response.json();
            if (data.success && data.user) {
                const user = data.user;

                // Display user info
                userName.textContent = user.username;
                userEmail.textContent = user.email;
                userAvatar.textContent = user.username.charAt(0).toUpperCase();
                userInfo.classList.add('active');

                // Load and display predictions
                await displayPredictions();
            }
        } else {
            // If not authenticated, hide user info
            userInfo.classList.remove('active');
            hidePredictions();
        }
    } catch (error) {
        console.error('Failed to fetch user info:', error);
        userInfo.classList.remove('active');
        hidePredictions();
    }
}

// Display predictions history
async function displayPredictions() {
    const predictionsList = document.getElementById('predictionsList');

    try {
        const response = await fetch(`${API_BASE}/my-predictions`, {
            credentials: 'include'
        });

        if (response.ok) {
            const data = await response.json();
            if (data.success && data.predictions && data.predictions.length > 0) {
                predictionsList.innerHTML = '';

                data.predictions.forEach((pred, index) => {
                    // Item rendering logic remains the same...
                    const predItem = document.createElement('div');
                    predItem.className = 'prediction-item';

                    let dateStr = 'Unknown';
                    try {
                        const date = new Date(pred.predicted_at);
                        if (!isNaN(date.getTime())) {
                            const options = {
                                year: 'numeric', month: 'short', day: 'numeric',
                                hour: '2-digit', minute: '2-digit', second: '2-digit',
                                hour12: true
                            };
                            dateStr = date.toLocaleString(undefined, options);
                        }
                    } catch (e) {
                        dateStr = pred.predicted_at || 'Unknown';
                    }

                    const probClass = pred.prediction === 1 ? 'parkinsons' : 'control';
                    const probValue = pred.prediction === 1 ? pred.probability_parkinsons : pred.probability_control;

                    predItem.innerHTML = `
                        <div class="prediction-header">
                            <span class="prediction-label">${pred.prediction_label}</span>
                            <span class="prediction-date">${dateStr}</span>
                        </div>
                        <div class="prediction-probability ${probClass}">
                            Probability: ${probValue.toFixed(1)}% | Confidence: ${pred.confidence}
                        </div>
                    `;

                    predictionsList.appendChild(predItem);
                });

                // Do NOT auto-show history anymore
                // predictionsHistory.classList.add('active'); 
            } else {
                predictionsList.innerHTML = '<div style="text-align: center; color: #999; padding: 10px;">No recent activity</div>';
            }
        }
    } catch (error) {
        console.error('Failed to fetch predictions:', error);
    }
}

// Recent Activity Toggle Logic
document.addEventListener('DOMContentLoaded', () => {
    const recentActivityBtn = document.getElementById('recentActivityBtn');
    const closeActivityBtn = document.getElementById('closeActivityBtn');
    const predictionsHistory = document.getElementById('predictionsHistory');

    // Set button icon to a simple clock or history icon using text/emoji for simplicity
    // or rely on Google Fonts Material Symbols if imported. Using emoji for now.
    if (recentActivityBtn) {
        recentActivityBtn.innerHTML = '🕒';

        recentActivityBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            const isActive = predictionsHistory.classList.contains('active');

            if (isActive) {
                predictionsHistory.classList.remove('active');
                predictionsHistory.style.display = 'none';
            } else {
                predictionsHistory.classList.add('active');
                predictionsHistory.style.display = 'block';
                // Refresh data when opening
                displayPredictions();
            }
        });
    }

    if (closeActivityBtn) {
        closeActivityBtn.addEventListener('click', () => {
            predictionsHistory.classList.remove('active');
            predictionsHistory.style.display = 'none';
        });
    }

    // Close when clicking outside
    document.addEventListener('click', (e) => {
        if (predictionsHistory && predictionsHistory.classList.contains('active')) {
            if (!predictionsHistory.contains(e.target) && e.target !== recentActivityBtn) {
                predictionsHistory.classList.remove('active');
                predictionsHistory.style.display = 'none';
            }
        }
    });
});

// Hide predictions
function hidePredictions() {
    const predictionsHistory = document.getElementById('predictionsHistory');
    predictionsHistory.classList.remove('active');
}

// Hide user info
function hideUserInfo() {
    const userInfo = document.getElementById('userInfo');
    userInfo.classList.remove('active');
    hidePredictions();
}

// Handle session expiration - logout and show login modal
async function handleSessionExpiration() {
    try {
        // Call logout endpoint to clear server session
        await fetch(`${API_BASE}/logout`, {
            method: 'POST',
            credentials: 'include'
        });
    } catch (e) {
        console.error('Logout error:', e);
    }

    // Hide registration modal and show auth modal
    const authModal = document.getElementById('authModal');
    const registrationModal = document.getElementById('registrationModal');
    authModal.classList.add('active');
    registrationModal.classList.remove('active');

    // Hide user info
    hideUserInfo();

    // Reset to login tab
    switchAuthTab('login');
}

// Check authentication status
async function checkAuthStatus() {
    const authModal = document.getElementById('authModal');
    const registrationModal = document.getElementById('registrationModal');

    try {
        const response = await fetch(`${API_BASE}/check-auth`, {
            credentials: 'include'
        });
        const data = await response.json();

        if (data.authenticated) {
            // User is authenticated, check if they have registered
            // Display user info first
            await displayUserInfo();
            loadFutureRisk(); // Load forecasting data if authenticated

            // Check if user has already registered
            try {
                const profileResponse = await fetch(`${API_BASE}/my-profile`, {
                    credentials: 'include'
                });

                if (profileResponse.ok) {
                    const profileData = await profileResponse.json();
                    if (profileData.success && profileData.user.registration_count > 0) {
                        // User has already registered, show Daily Check-in
                        authModal.classList.remove('active');
                        registrationModal.classList.remove('active');
                        showDailyCheckin();
                    } else {
                        // User is logged in but hasn't registered yet
                        authModal.classList.remove('active');
                        registrationModal.classList.add('active');
                    }
                } else {
                    // If profile check fails, show registration modal
                    authModal.classList.remove('active');
                    registrationModal.classList.add('active');
                }
            } catch (error) {
                console.error('Profile check failed:', error);
                // On error, show registration modal
                authModal.classList.remove('active');
                registrationModal.classList.add('active');
            }
        } else {
            // User is not authenticated, show auth modal and hide registration
            authModal.classList.add('active');
            registrationModal.classList.remove('active');
            // Hide user info
            hideUserInfo();
        }
    } catch (error) {
        console.error('Auth check failed:', error);
        // On error, default to showing auth modal
        authModal.classList.add('active');
        registrationModal.classList.remove('active');
        hideUserInfo();
    }
}

// Setup authentication forms
function setupAuthForms() {
    const loginForm = document.getElementById('loginForm');
    const signupForm = document.getElementById('signupForm');
    const authModal = document.getElementById('authModal');
    const registrationModal = document.getElementById('registrationModal');

    // Login form handler
    loginForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const loginBtn = document.getElementById('loginBtn');
        loginBtn.disabled = true;
        loginBtn.textContent = 'Logging in...';

        const formData = {
            username: document.getElementById('loginUsername').value.trim(),
            password: document.getElementById('loginPassword').value
        };

        try {
            const response = await fetch(`${API_BASE}/login`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                credentials: 'include',
                body: JSON.stringify(formData)
            });

            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.error || 'Login failed');
            }

            const result = await response.json();
            console.log('Login successful:', result);

            // Hide auth modal
            authModal.classList.remove('active');

            // Display user info
            await displayUserInfo();
            loadFutureRisk(); // Initial load of forecasting data

            // Check if user has already registered
            try {
                const profileResponse = await fetch(`${API_BASE}/my-profile`, {
                    credentials: 'include'
                });

                if (profileResponse.ok) {
                    const profileData = await profileResponse.json();
                    if (profileData.success && profileData.user.registration_count > 0) {
                        // User has already registered, show Daily Check-in
                        registrationModal.classList.remove('active');
                        showDailyCheckin();
                    } else {
                        // User is logged in but hasn't registered yet
                        registrationModal.classList.add('active');
                    }
                } else {
                    // If profile check fails, show registration modal
                    registrationModal.classList.add('active');
                }
            } catch (error) {
                console.error('Profile check failed:', error);
                // On error, show registration modal
                registrationModal.classList.add('active');
            }

            loginBtn.disabled = false;
            loginBtn.textContent = 'Login';

        } catch (error) {
            console.error('Login error:', error);
            alert('Login failed: ' + error.message);
            loginBtn.disabled = false;
            loginBtn.textContent = 'Login';
        }
    });

    // Signup form handler
    signupForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const signupBtn = document.getElementById('signupBtn');
        signupBtn.disabled = true;
        signupBtn.textContent = 'Signing up...';

        const formData = {
            username: document.getElementById('signupUsername').value.trim(),
            email: document.getElementById('signupEmail').value.trim(),
            password: document.getElementById('signupPassword').value
        };

        try {
            const response = await fetch(`${API_BASE}/signup`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                credentials: 'include',
                body: JSON.stringify(formData)
            });

            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.error || 'Signup failed');
            }

            const result = await response.json();
            console.log('Signup successful:', result);

            // Hide auth modal
            authModal.classList.remove('active');

            // Display user info
            await displayUserInfo();

            // New signups always need to register, so show registration modal
            registrationModal.classList.add('active');

            signupBtn.disabled = false;
            signupBtn.textContent = 'Sign Up';

        } catch (error) {
            console.error('Signup error:', error);
            alert('Signup failed: ' + error.message);
            signupBtn.disabled = false;
            signupBtn.textContent = 'Sign Up';
        }
    });
}

// Setup registration form
function setupRegistrationForm() {
    const registrationForm = document.getElementById('registrationForm');
    const registrationModal = document.getElementById('registrationModal');

    registrationForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const submitBtn = document.getElementById('submitBtn');
        submitBtn.disabled = true;
        submitBtn.textContent = 'Registering...';

        const formData = {
            name: document.getElementById('name').value.trim(),
            age: parseInt(document.getElementById('age').value),
            place: document.getElementById('place').value.trim(),
            occupation: document.getElementById('occupation').value.trim()
        };

        try {
            const response = await fetch(`${API_BASE}/register`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                credentials: 'include',
                body: JSON.stringify(formData)
            });

            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.error || 'Registration failed');
            }

            const result = await response.json();
            userData = formData;

            // Hide registration modal and show Daily Check-in
            registrationModal.classList.remove('active');
            showDailyCheckin();

            // Show success message
            console.log('Registration successful:', result);
            alert('Registration completed successfully! Please complete your daily check-in to proceed.');

        } catch (error) {
            console.error('Registration error:', error);

            // Check if this is a session expiration error
            if (error.message.includes('Session expired') || error.message.includes('Invalid session')) {
                // Auto-logout and show login modal
                await handleSessionExpiration();
                alert('Your session has expired. Please login again to continue.');
            } else {
                alert('Registration failed: ' + error.message);
            }

            submitBtn.disabled = false;
            submitBtn.textContent = 'Register & Continue';
        }
    });
}

// ──────────────────────────────────────
// Daily Check-in Modal
// ──────────────────────────────────────

/** Show the daily check-in modal */
function showDailyCheckin() {
    const modal = document.getElementById('dailyCheckinModal');
    if (modal) modal.classList.add('active');
}

/** Update the visible badge next to a range slider */
function updateRangeBadge(sliderId, badgeId, value) {
    const badge = document.getElementById(badgeId);
    if (badge) badge.textContent = value;
    // Update slider fill colour via CSS gradient
    const slider = document.getElementById(sliderId);
    if (slider) {
        const pct = ((value - slider.min) / (slider.max - slider.min)) * 100;
        slider.style.background = `linear-gradient(to right, var(--primary-color) ${pct}%, var(--border-color) ${pct}%)`;
    }
}

/** Wire up the daily check-in form submit */
function setupDailyCheckinForm() {
    const form = document.getElementById('dailyCheckinForm');
    const modal = document.getElementById('dailyCheckinModal');
    const startBtn = document.getElementById('startBtn');
    if (!form) return;

    form.addEventListener('submit', (e) => {
        e.preventDefault();

        // Read medication radio
        const medRadio = document.querySelector('input[name="checkinMed"]:checked');
        if (!medRadio) {
            alert('Please answer all questions before continuing.');
            return;
        }

        // Save to global dailyContext
        dailyContext.medication_taken = medRadio.value;
        dailyContext.stress_level = parseInt(document.getElementById('checkinStress').value);
        dailyContext.anger_level = parseInt(document.getElementById('checkinAnger').value);
        dailyContext.fatigue = null; // Not asked in check-in; stays null

        // Mirror into hidden context form elements (backward compat)
        const medSel = document.getElementById('medicationTaken');
        const stressInp = document.getElementById('stressLevel');
        const angerInp = document.getElementById('angerLevel');
        if (medSel) medSel.value = dailyContext.medication_taken;
        if (stressInp) stressInp.value = dailyContext.stress_level;
        if (angerInp) angerInp.value = dailyContext.anger_level;

        // Close modal and unlock Start Test
        if (modal) modal.classList.remove('active');
        if (startBtn) {
            startBtn.disabled = false;
            startBtn.title = '';
        }

        console.log('[Check-in] Saved:', dailyContext);
    });
}

// Check API health
async function checkHealth() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        const data = await response.json();

        if (data.model_loaded) {
            statusMessage.innerHTML = '<span class="status-indicator green"></span><span>Model loaded and ready</span>';
            statusMessage.style.display = 'none';
            resultsSection.style.display = 'block';
        } else {
            statusMessage.innerHTML = '<span class="status-indicator red"></span><span>Model not loaded. Please train the model first.</span>';
        }
    } catch (error) {
        console.error('Health check failed:', error);
        statusMessage.innerHTML = '<span class="status-indicator red"></span><span>Cannot connect to server. Make sure the Flask server is running.</span>';
    }
}

// Start test
startBtn.addEventListener('click', () => {
    if (!isRecording) {
        startRecording();
    }
});

// Reset test
resetBtn.addEventListener('click', () => {
    resetTest();
});

// Analyze and predict
analyzeBtn.addEventListener('click', async () => {
    if (keystrokes.length === 0) {
        alert('Please type something first!');
        return;
    }

    // Show context form
    const contextForm = document.getElementById('contextForm');
    if (contextForm) {
        contextForm.style.display = 'block';
    }

    await analyzeAndPredict();
});

// Start recording keystrokes
function startRecording() {
    isRecording = true;
    keystrokes = [];
    startTime = Date.now();

    typingBox.disabled = false;
    typingBox.value = '';
    typingBox.focus();

    startBtn.disabled = true;
    resetBtn.disabled = false;
    analyzeBtn.disabled = false;

    // Start timer
    timerInterval = setInterval(updateTimer, 100);

    // Record keystrokes
    typingBox.addEventListener('keydown', recordKeyDown);
    typingBox.addEventListener('keyup', recordKeyUp);
}

// Record key down
function recordKeyDown(event) {
    // Only record printable characters (single char keys)
    const key = event.key;

    // Skip special keys that aren't single characters or are control characters
    if (key.length !== 1 || key === '\n' || key === '\r' || key === '\t' ||
        key === 'Enter' || key === 'Tab' || key === 'Shift' || key === 'Control' ||
        key === 'Alt' || key === 'Meta' || key === 'Backspace' || key === 'Delete' ||
        key === 'ArrowLeft' || key === 'ArrowRight' || key === 'ArrowUp' || key === 'ArrowDown') {
        return;
    }

    const pressTime = (Date.now() - startTime) / 1000; // Convert to seconds

    // Create new keystroke entry
    const keystroke = {
        key: key,
        press_time: pressTime,
        release_time: null
    };

    keystrokes.push(keystroke);

    // Update character count
    updateCharCount();
}

// Record key up
function recordKeyUp(event) {
    // Only record printable characters (single char keys)
    const key = event.key;

    // Skip special keys that aren't single characters
    if (!key || key.length !== 1) {
        return;
    }

    const releaseTime = (Date.now() - startTime) / 1000; // Convert to seconds

    // Find the most recent unreleased keystroke for this key (working backwards)
    for (let i = keystrokes.length - 1; i >= 0; i--) {
        const keystroke = keystrokes[i];
        if (keystroke.key === key && keystroke.release_time === null) {
            keystroke.release_time = releaseTime;
            break;
        }
    }

    // Update character count
    updateCharCount();
}

// Update character count
function updateCharCount() {
    const typedText = typingBox.value;
    charCount.textContent = typedText.length;
}

// Update timer
function updateTimer() {
    if (startTime) {
        const elapsed = (Date.now() - startTime) / 1000;
        timer.textContent = elapsed.toFixed(1);
    }
}

// Reset test
function resetTest() {
    isRecording = false;
    keystrokes = [];
    startTime = null;

    typingBox.disabled = true;
    typingBox.value = '';
    typingBox.removeEventListener('keydown', recordKeyDown);
    typingBox.removeEventListener('keyup', recordKeyUp);

    startBtn.disabled = false;
    resetBtn.disabled = true;
    analyzeBtn.disabled = true;

    charCount.textContent = '0';
    timer.textContent = '0.0';

    // Hide Recommended Action card
    const actionCard = document.getElementById('actionCard');
    const actionText = document.getElementById('actionText');
    const actionRiskBadge = document.getElementById('actionRiskBadge');
    if (actionCard) {
        actionCard.className = 'action-card';
        if (actionText) actionText.textContent = '—';
        if (actionRiskBadge) actionRiskBadge.textContent = '—';
    }

    // Hide Personalized Recommendation Panel
    const recPanel = document.getElementById('recPanel');
    if (recPanel) {
        recPanel.className = 'rec-panel';
        const recStepsList = document.getElementById('recStepsList');
        const recAlertsList = document.getElementById('recAlertsList');
        const recPanelBadge = document.getElementById('recPanelBadge');
        if (recStepsList) recStepsList.innerHTML = '';
        if (recAlertsList) recAlertsList.innerHTML = '';
        if (recPanelBadge) recPanelBadge.textContent = '—';
    }

    if (timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
    }

    // Clear results
    metricsGrid.innerHTML = '';
    predictionLabel.textContent = '-';
    predictionValue.textContent = '-';
    confidenceBadge.textContent = 'Confidence: -';
    barControl.style.width = '0%';
    barParkinsons.style.width = '0%';
    valueControl.textContent = '0%';
    valueParkinsons.textContent = '0%';

    // Clear XAI
    const xaiContainer = document.getElementById('xaiContainer');
    if (xaiContainer) {
        xaiContainer.style.display = 'none';
        document.getElementById('xaiFeatures').innerHTML = '';
        document.getElementById('xaiContext').innerHTML = '';
    }
}

// Analyze and predict
async function analyzeAndPredict() {
    try {
        analyzeBtn.disabled = true;
        analyzeBtn.textContent = 'Analyzing...';

        const referenceText = targetText.textContent.trim();
        const typedText = typingBox.value;

        // Prepare keystroke data - filter out invalid entries
        const validKeystrokes = keystrokes
            .filter(k => k && k.key && k.key.length === 1 && k.release_time !== null && k.release_time > k.press_time)
            .map(k => ({
                key: String(k.key), // Ensure it's a string
                press_time: Number(k.press_time), // Ensure it's a number
                release_time: Number(k.release_time) // Ensure it's a number
            }));

        if (validKeystrokes.length === 0) {
            alert('No valid keystroke data recorded. Please type something and try again.');
            return;
        }

        // Use dailyContext (set via check-in modal) — fall back to DOM if somehow not set
        const medicationTaken = dailyContext.medication_taken
            || document.getElementById('medicationTaken')?.value || null;
        const stressLevel = dailyContext.stress_level
            ?? (document.getElementById('stressLevel')?.value ? parseInt(document.getElementById('stressLevel').value) : null);
        const angerLevel = dailyContext.anger_level
            ?? (document.getElementById('angerLevel')?.value ? parseInt(document.getElementById('angerLevel').value) : null);
        const fatigue = dailyContext.fatigue
            ?? (document.getElementById('fatigue')?.value ? parseInt(document.getElementById('fatigue').value) : null);

        // Prepare request body with additional context
        const requestBody = {
            keystrokes: validKeystrokes,
            reference_text: referenceText
        };

        // Add optional context fields if provided
        if (medicationTaken) requestBody.medication_taken = medicationTaken;
        if (stressLevel !== null) requestBody.stress_level = stressLevel;
        if (angerLevel !== null) requestBody.anger_level = angerLevel;
        if (fatigue !== null) requestBody.fatigue = fatigue;

        // Send to API
        const response = await fetch(`${API_BASE}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            credentials: 'include',
            body: JSON.stringify(requestBody)
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Prediction failed');
        }

        const result = await response.json();
        displayResults(result);

    } catch (error) {
        console.error('Prediction error:', error);
        alert('Error: ' + error.message);
    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = 'Analyze & Predict';
    }
}

// Display results
function displayResults(result) {
    // Display metrics
    const metrics = result.metrics;
    const metricLabels = [
        { key: 'mean_hold_time', label: 'Mean Hold Time', unit: 'ms' },
        { key: 'std_hold_time', label: 'Std Hold Time', unit: 'ms' },
        { key: 'mean_flight_time', label: 'Mean Flight Time', unit: 'ms' },
        { key: 'std_flight_time', label: 'Std Flight Time', unit: 'ms' },
        { key: 'typing_speed_wpm', label: 'Typing Speed', unit: 'WPM' },
        { key: 'typing_accuracy', label: 'Accuracy', unit: '%' }
    ];

    metricsGrid.innerHTML = metricLabels.map(metric => {
        const value = metrics[metric.key] || 0;
        return `
            <div class="metric-card">
                <div class="metric-label">${metric.label}</div>
                <div class="metric-value">
                    ${value.toFixed(2)}<span class="metric-unit">${metric.unit}</span>
                </div>
            </div>
        `;
    }).join('');

    // Display prediction (use calibrated values)
    const finalProbParkinsons = result.calibrated_probability_parkinsons !== undefined
        ? result.calibrated_probability_parkinsons
        : result.probability_parkinsons;
    const finalProbControl = 100 - finalProbParkinsons;

    predictionLabel.textContent = result.prediction_label;
    predictionValue.textContent = `${finalProbParkinsons.toFixed(1)}%`;

    // Show confidence with calibration indicator
    let confidenceText = `Confidence: ${result.confidence}`;
    if (result.calibration_applied) {
        confidenceText += ' (Calibrated)';
    }
    confidenceBadge.textContent = confidenceText;

    // Medication highlight
    const medBadge = document.getElementById('medicationBadge');
    if (medBadge) {
        medBadge.textContent = result.adjustment_label || (result.medication_adjusted ? 'Medication Adjusted' : 'Unadjusted');
        medBadge.style.display = 'inline-flex';
        if (result.medication_adjusted) {
            medBadge.classList.add('adjusted');
        } else {
            medBadge.classList.remove('adjusted');
        }
    }

    // Update probability bars
    barControl.style.width = `${finalProbControl}%`;
    barParkinsons.style.width = `${finalProbParkinsons}%`;

    valueControl.textContent = `${finalProbControl.toFixed(1)}%`;
    valueParkinsons.textContent = `${finalProbParkinsons.toFixed(1)}%`;

    // Display Recommended Action
    const actionCard = document.getElementById('actionCard');
    const actionText = document.getElementById('actionText');
    const actionRiskBadge = document.getElementById('actionRiskBadge');
    if (actionCard && actionText && actionRiskBadge && result.recommended_action) {
        actionText.textContent = result.recommended_action;
        actionRiskBadge.textContent = result.risk_category + ' Risk';
        actionCard.className = 'action-card visible';
    }

    // Display Personalized Recommendation Panel
    if (result.recommendations) {
        renderRecommendations(result.recommendations);
    }

    // Display Clinical Insights (XAI)
    if (result.xai_report) {
        renderXAI(result.xai_report);
    }

    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Refresh predictions display after new prediction
    displayPredictions();

    // Refresh history if on history tab
    if (document.getElementById('historyTab')?.classList.contains('active')) {
        loadAssessmentHistory();
    }

    // Always update future risk projections when results are shown
    loadFutureRisk();
}

// Dashboard Tab Switching
function switchDashboardTab(tab) {
    const resultsTab = document.getElementById('resultsTab');
    const historyTab = document.getElementById('historyTab');
    const resultsSection = document.getElementById('resultsSection');
    const historySection = document.getElementById('historySection');

    if (tab === 'results') {
        resultsTab.classList.add('active');
        historyTab.classList.remove('active');
        resultsSection.style.display = 'block';
        historySection.style.display = 'none';
        loadFutureRisk(); // Refresh forecast projections
    } else if (tab === 'history') {
        historyTab.classList.add('active');
        resultsTab.classList.remove('active');
        historySection.style.display = 'block';
        resultsSection.style.display = 'none';
        loadAssessmentHistory();
    }
}

// Load Assessment History
async function loadAssessmentHistory() {
    try {
        const response = await fetch(`${API_BASE}/my-assessments`, {
            credentials: 'include'
        });

        if (!response.ok) {
            throw new Error('Failed to load assessment history');
        }

        const data = await response.json();
        if (data.success && data.assessments) {
            displayAssessmentHistory(data.assessments);
            loadTrendData(data.assessments);
            loadFutureRisk(); // Load predictive forecasting
        }
    } catch (error) {
        console.error('Error loading assessment history:', error);
        const tbody = document.getElementById('historyTableBody');
        if (tbody) {
            tbody.innerHTML = '<tr><td colspan="7" style="text-align: center; color: #999;">No assessment history available</td></tr>';
        }
    }
}

// Load Trend Statistics
async function loadTrendData(assessments) {
    try {
        const response = await fetch(`${API_BASE}/assessment-stats`, {
            credentials: 'include'
        });

        if (!response.ok) {
            throw new Error('Failed to load trend data');
        }

        const data = await response.json();
        if (data.success && data.trends) {
            renderCharts(data.trends, assessments, data.stats);
        }
    } catch (error) {
        console.error('Error loading trend data:', error);
    }
}

// Display Assessment History Table
function displayAssessmentHistory(assessments) {
    const tbody = document.getElementById('historyTableBody');
    if (!tbody) return;

    if (assessments.length === 0) {
        tbody.innerHTML = '<tr><td colspan="7" style="text-align: center; color: #999;">No assessments yet</td></tr>';
        return;
    }

    tbody.innerHTML = assessments.map(assessment => {
        const date = new Date(assessment.timestamp);
        const dateStr = date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
        const riskClass = assessment.risk_category.toLowerCase();

        return `
            <tr>
                <td>${dateStr}</td>
                <td>${assessment.model_probability_score.toFixed(1)}%</td>
                <td><span class="risk-badge ${riskClass}">${assessment.risk_category}</span></td>
                <td>${assessment.typing_speed_wpm.toFixed(1)} WPM</td>
                <td>${assessment.medication_taken || '-'}</td>
                <td>${assessment.stress_level || '-'}</td>
                <td>${assessment.anger_level || '-'}</td>
            </tr>
        `;
    }).join('');
}

// ──────────────────────────────────────
// Predictive Forecasting (Time-Series)
// ──────────────────────────────────────

/** Load Future Risk Data from Regression Engine */
async function loadFutureRisk() {
    const forecastContent = document.getElementById('forecastContent');
    if (!forecastContent) return;

    try {
        const response = await fetch(`${API_BASE}/future-risk`, {
            credentials: 'include'
        });

        if (!response.ok) {
            throw new Error('Failed to load future risk data');
        }

        const data = await response.json();
        if (data.success && data.forecast) {
            renderFutureRisk(data);
            if (data.trajectory) {
                renderFutureRiskChart(data);
                document.getElementById('forecastChartSection').style.display = 'block';
            }
        } else if (data.code === 'insufficient_data') {
            document.getElementById('forecastChartSection').style.display = 'none';
            forecastContent.innerHTML = `
                <div class="forecast-msg-insufficient">
                    <p>⚠️ ${data.error}</p>
                    <p style="margin-top:0.5rem; font-size:0.8rem; opacity:0.8;">
                        Trend-accurate projection requires a baseline of at least 3 longitudinal sessions.
                    </p>
                </div>
            `;
        }
    } catch (error) {
        console.error('Error loading future risk:', error);
        forecastContent.innerHTML = '<div class="forecast-msg-insufficient">Prediction unavailable</div>';
    }
}

/** Render Forecasting Card with Projections */
function renderFutureRisk(data) {
    const forecastContent = document.getElementById('forecastContent');
    if (!forecastContent || !data.forecast) return;

    const trendColor = data.trend === 'increasing' ? 'var(--danger-color)' :
        data.trend === 'decreasing' ? 'var(--success-color)' :
            'var(--primary-color)';

    const trendIcon = data.trend === 'increasing' ? '📈' :
        data.trend === 'decreasing' ? '📉' :
            '📊';

    forecastContent.innerHTML = `
        <div class="forecast-grid">
            <div class="forecast-item">
                <div class="forecast-label">3M Proj.</div>
                <div class="forecast-trend-icon">${trendIcon}</div>
                <div class="forecast-value" style="color: ${trendColor}">${data.forecast['3m']}%</div>
            </div>
            <div class="forecast-item">
                <div class="forecast-label">6M Proj.</div>
                <div class="forecast-trend-icon">${trendIcon}</div>
                <div class="forecast-value" style="color: ${trendColor}">${data.forecast['6m']}%</div>
            </div>
            <div class="forecast-item">
                <div class="forecast-label">1Y Proj.</div>
                <div class="forecast-trend-icon">${trendIcon}</div>
                <div class="forecast-value" style="color: ${trendColor}">${data.forecast['1y']}%</div>
            </div>
        </div>
    `;
}

/** Render Future Risk Trajectory Line Chart */
let futureRiskChart = null;
function renderFutureRiskChart(data) {
    const ctx = document.getElementById('futureRiskChart');
    if (!ctx || !data.trajectory) return;

    if (futureRiskChart) futureRiskChart.destroy();

    const labels = data.trajectory.map(item => `W${item.week}`);
    const risks = data.trajectory.map(item => item.risk);

    futureRiskChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Projected Risk (%)',
                data: risks,
                borderColor: 'rgba(99, 102, 241, 1)',
                backgroundColor: 'rgba(99, 102, 241, 0.1)',
                borderWidth: 2,
                pointRadius: 0,
                pointHitRadius: 10,
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    mode: 'index',
                    intersect: false,
                    callbacks: {
                        label: function (context) {
                            return `Risk: ${context.parsed.y}%`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: {
                        callback: function (val, index) {
                            // Show labels for weeks 0, 13 (3m), 26 (6m), 39 (9m), 52 (1y)
                            return index % 13 === 0 ? labels[index] : '';
                        },
                        maxRotation: 0,
                        autoSkip: false,
                        font: { size: 10 }
                    }
                },
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        stepSize: 25,
                        callback: value => value + '%',
                        font: { size: 10 }
                    }
                }
            }
        }
    });
}

// Render Charts
let riskTrendChart = null;
let biomarkerChart = null;
let stabilityChart = null;
let riskTimelineChart = null;

function renderCharts(trends, assessments, stats) {
    // Risk Trend Chart
    const riskCtx = document.getElementById('riskTrendChart');
    if (riskCtx && trends.length > 0) {
        if (riskTrendChart) riskTrendChart.destroy();

        const dates = trends.map(t => new Date(t.date).toLocaleDateString());
        const probabilities = trends.map(t => t.risk_probability);

        riskTrendChart = new Chart(riskCtx, {
            type: 'line',
            data: {
                labels: dates,
                datasets: [{
                    label: 'Risk Probability (%)',
                    data: probabilities,
                    borderColor: '#667eea',
                    backgroundColor: 'rgba(102, 126, 234, 0.1)',
                    tension: 0.4,
                    fill: true
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100
                    }
                }
            }
        });
    }

    // Risk Category Timeline Bar Chart
    renderRiskTimelineChart(trends);

    // Biomarker Stability Chart
    const biomarkerCtx = document.getElementById('biomarkerChart');
    if (biomarkerCtx && assessments.length > 0) {
        if (biomarkerChart) biomarkerChart.destroy();

        const dates = assessments.map(a => new Date(a.timestamp).toLocaleDateString());
        const speeds = assessments.map(a => a.typing_speed_wpm);
        const holdTimes = assessments.map(a => a.mean_hold_time);

        biomarkerChart = new Chart(biomarkerCtx, {
            type: 'line',
            data: {
                labels: dates,
                datasets: [
                    {
                        label: 'Typing Speed (WPM)',
                        data: speeds,
                        borderColor: '#27ae60',
                        backgroundColor: 'rgba(39, 174, 96, 0.1)',
                        yAxisID: 'y',
                        tension: 0.4
                    },
                    {
                        label: 'Mean Hold Time (ms)',
                        data: holdTimes,
                        borderColor: '#e74c3c',
                        backgroundColor: 'rgba(231, 76, 60, 0.1)',
                        yAxisID: 'y1',
                        tension: 0.4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                scales: {
                    y: {
                        type: 'linear',
                        position: 'left',
                        title: { display: true, text: 'Typing Speed (WPM)' }
                    },
                    y1: {
                        type: 'linear',
                        position: 'right',
                        title: { display: true, text: 'Hold Time (ms)' },
                        grid: { drawOnChartArea: false }
                    }
                }
            }
        });
    }

    // Neuromotor Stability Index Chart
    const stabilityCtx = document.getElementById('stabilityIndexChart');
    if (stabilityCtx && stats && stats.neuromotor_stability_index !== undefined) {
        if (stabilityChart) stabilityChart.destroy();

        // Calculate stability trend (simplified - using last few assessments)
        const recentAssessments = assessments.slice(-5);
        const stabilityScores = recentAssessments.map((a, idx) => {
            // Simplified stability calculation
            return stats.neuromotor_stability_index - (idx * 2);
        });

        stabilityChart = new Chart(stabilityCtx, {
            type: 'bar',
            data: {
                labels: recentAssessments.map(a => new Date(a.timestamp).toLocaleDateString()),
                datasets: [{
                    label: 'Stability Index',
                    data: stabilityScores,
                    backgroundColor: stabilityScores.map(s =>
                        s >= 70 ? '#27ae60' : s >= 50 ? '#f39c12' : '#e74c3c'
                    )
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100
                    }
                }
            }
        });
    }
}

// Render Personalized Recommendations Panel
function renderRecommendations(rec) {
    const recPanel = document.getElementById('recPanel');
    const stepsList = document.getElementById('recStepsList');
    const alertsList = document.getElementById('recAlertsList');
    const panelBadge = document.getElementById('recPanelBadge');
    if (!recPanel || !stepsList || !alertsList) return;

    // Set badge
    if (panelBadge) panelBadge.textContent = (rec.risk_category || '') + ' Risk';

    // Render steps
    stepsList.innerHTML = (rec.steps || []).map((step, i) => `
        <li class="rec-step">
            <span class="rec-step-num">${i + 1}</span>
            <span>${step}</span>
        </li>
    `).join('');

    // Render alerts
    alertsList.innerHTML = (rec.alerts || []).map(alert => `
        <div class="rec-alert alert-${alert.type}">
            <span class="rec-alert-icon">${alert.icon || ''}</span>
            <div class="rec-alert-body">
                <strong>${alert.title || ''}</strong>
                ${alert.message || ''}
            </div>
        </div>
    `).join('');

    // Show panel
    recPanel.className = 'rec-panel visible';
}

// Download Report
function downloadReport() {
    // Simple CSV export
    const tbody = document.getElementById('historyTableBody');
    if (!tbody) return;

    const rows = Array.from(tbody.querySelectorAll('tr'));

    let csv = 'Date & Time,Risk Score %,Risk Category,Typing Speed,Hold Time,Medication,Stress\n';

    rows.forEach(row => {
        const cells = Array.from(row.querySelectorAll('td'));
        if (cells.length > 0) {
            csv += cells.map(cell => {
                const text = cell.textContent.trim();
                return `"${text}"`;
            }).join(',') + '\n';
        }
    });

    const blob = new Blob([csv], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `parkinson_assessment_report_${new Date().toISOString().split('T')[0]}.csv`;
    a.click();
    window.URL.revokeObjectURL(url);
}

/** Setup Multi-Condition Risk Dashboard Button and Modal listeners */
function setupMultiRiskDashboard() {
    const dashboardBtn = document.getElementById('multiRiskDashboardBtn');
    const dashboardModal = document.getElementById('multiRiskDashboardModal');
    const closeBtn = document.getElementById('closeDashboardBtn');

    if (!dashboardBtn || !dashboardModal) return;

    dashboardBtn.addEventListener('click', () => {
        dashboardModal.classList.add('active');
        loadMultiRisk();
    });

    if (closeBtn) {
        closeBtn.addEventListener('click', () => {
            dashboardModal.classList.remove('active');
        });
    }

    // Close on outside click
    window.addEventListener('click', (e) => {
        if (e.target === dashboardModal) {
            dashboardModal.classList.remove('active');
        }
    });
}

/** Fetch Multi-Risk data from API */
async function loadMultiRisk() {
    const content = document.getElementById('multiRiskDashboardContent');
    if (!content) return;

    // Show loading state
    content.innerHTML = `
        <div class="dashboard-loading">
            <div class="spinner"></div>
            <p>Analyzing clinical biomarkers...</p>
        </div>
    `;

    try {
        const response = await fetch(`${API_BASE}/multi-risk`, {
            credentials: 'include'
        });

        const result = await response.json();
        if (result.success && result.status === 'data_available') {
            renderMultiDashboard(result);
        } else if (result.status === 'no_data') {
            content.innerHTML = `
                <div class="dashboard-loading">
                    <span style="font-size: 3rem;">📊</span>
                    <h3>No Assessment Data Yet</h3>
                    <p style="color: var(--text-secondary);">${result.message}</p>
                </div>
            `;
        } else {
            throw new Error(result.error || 'Failed to load dashboard');
        }
    } catch (error) {
        console.error('Dashboard error:', error);
        content.innerHTML = `
            <div class="dashboard-loading">
                <span style="font-size: 3rem; color: var(--danger-color);">⚠️</span>
                <h3>Load Failed</h3>
                <p style="color: var(--text-secondary);">${error.message}</p>
            </div>
        `;
    }
}

/** Render Multi-Condition Risk Dashboard Cards */
function renderMultiDashboard(data) {
    const content = document.getElementById('multiRiskDashboardContent');
    if (!content || !data.risks) return;

    const conditionData = [
        {
            id: 'parkinsons',
            title: "Parkinson's Disease",
            risk: data.risks.parkinsons,
            trend: data.trends.parkinsons,
            icon: '🧠',
            desc: "Based on fine motor coordination, flight time variability, and model ensemble scores."
        },
        {
            id: 'et',
            title: "Essential Tremor",
            risk: data.risks.essential_tremor,
            trend: data.trends.essential_tremor,
            icon: '👋',
            desc: "Screening for high-frequency micro-fluctuations in hold and release biomarkers."
        },
        {
            id: 'cd',
            title: "Cognitive Decline",
            risk: data.risks.cognitive_decline,
            trend: data.trends.cognitive_decline,
            icon: '🧩',
            desc: "Evaluates delayed reaction times and longitudinal stability of neuro-motor speed."
        }
    ];

    content.innerHTML = conditionData.map(item => {
        const statusClass = item.risk > 60 ? 'dashboard-status-high' :
            item.risk > 30 ? 'dashboard-status-moderate' :
                'dashboard-status-stable';

        const statusText = item.risk > 60 ? 'High Risk' :
            item.risk > 30 ? 'Moderate' :
                'Healthy / Stable';

        const color = item.risk > 60 ? 'var(--danger-color)' :
            item.risk > 30 ? 'var(--warning-color)' :
                'var(--success-color)';

        return `
            <div class="dashboard-card" id="card-${item.id}">
                <div class="dashboard-card-header">
                    <div class="dashboard-card-title">${item.title}</div>
                    <span style="font-size: 1.25rem;">${item.icon}</span>
                </div>
                
                <div class="dashboard-risk-score" style="color: ${color}">
                    ${item.risk}%
                </div>

                <div class="dashboard-progress-bg">
                    <div class="dashboard-progress-fill" style="width: ${item.risk}%; background: ${color}"></div>
                </div>

                <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 0.5rem;">
                    <span class="dashboard-status ${statusClass}">${statusText}</span>
                    <span style="font-size: 0.75rem; color: var(--text-secondary); font-weight: 500;">
                        Trend: ${item.trend}
                    </span>
                </div>

                <p class="dashboard-card-desc">${item.desc}</p>
            </div>
        `;
    }).join('');
}
/** Render Risk Category Timeline Bar Chart */
function renderRiskTimelineChart(trends) {
    const ctx = document.getElementById('riskTimelineChart');
    if (!ctx || !trends || trends.length === 0) return;

    if (riskTimelineChart) riskTimelineChart.destroy();

    const labels = trends.map(t => new Date(t.date).toLocaleDateString());
    const data = trends.map(t => t.risk_probability);

    // Get colors from CSS variables
    const style = getComputedStyle(document.body);
    const colors = trends.map(t => {
        const cat = t.risk_category.toLowerCase();
        if (cat === 'low') return style.getPropertyValue('--success-color').trim();
        if (cat === 'early') return style.getPropertyValue('--warning-color').trim();
        if (cat === 'moderate') return '#f97316'; // Manual orange
        if (cat === 'high') return style.getPropertyValue('--danger-color').trim();
        return '#6366f1';
    });

    riskTimelineChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Risk Probability (%)',
                data: data,
                backgroundColor: colors,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: { display: true, text: 'Risk %' }
                }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        afterLabel: (context) => {
                            const trend = trends[context.dataIndex];
                            return `Category: ${trend.risk_category}`;
                        }
                    }
                }
            }
        }
    });
}

/** Render Explainable AI (XAI) clinical insights */
function renderXAI(report) {
    const container = document.getElementById('xaiContainer');
    const summary = document.getElementById('xaiSummary');
    const featuresList = document.getElementById('xaiFeatures');
    const contextList = document.getElementById('xaiContext');

    if (!container || !report) return;

    // Set summary text
    if (summary) summary.textContent = report.summary;

    // Render features influence
    if (featuresList && report.top_features) {
        featuresList.innerHTML = report.top_features.map(feat => `
            <div class="xai-feature-item">
                <span class="xai-feature-label">${feat.label}</span>
                <div class="xai-feature-bar-wrap">
                    <div class="xai-feature-bar" style="width: ${feat.contribution_pct}%"></div>
                </div>
                <span class="xai-feature-value">${feat.contribution_pct}%</span>
            </div>
        `).join('');
    }

    // Render context influence
    if (contextList) {
        if (report.context_influence && report.context_influence.length > 0) {
            contextList.innerHTML = report.context_influence.map(ctx => `
                <div class="xai-context-item">
                    <span>Factor: <strong>${ctx.factor}</strong></span>
                    <span class="xai-context-impact">${ctx.effect}</span>
                </div>
            `).join('');
            contextList.style.display = 'block';
        } else {
            contextList.style.display = 'none';
        }
    }

    // Show container
    container.style.display = 'block';
}
