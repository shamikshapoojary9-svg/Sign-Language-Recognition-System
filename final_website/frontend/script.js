const PLACEHOLDER = "Recognized text will appear here...";

function getRecognizedText() {
    const output = document.getElementById("recognizedText");
    if (!output) return "";
    const text = output.textContent.trim();
    return text.includes("will appear here") ? "" : text;
}

document.addEventListener("DOMContentLoaded", function () {
    const textInput = document.getElementById("textInput");
    const voiceSelect = document.getElementById("voiceSelect");
    const speakBtn = document.getElementById("speakBtn");
    const pauseBtn = document.getElementById("pauseBtn");
    const resumeBtn = document.getElementById("resumeBtn");
    const stopBtn = document.getElementById("stopBtn");
    const audioStatus = document.getElementById("audioStatus");
    const speakRecognizedBtn = document.getElementById("speakRecognizedText");
    let voices = [];

    function loadVoices() {
        voices = window.speechSynthesis.getVoices();
        voiceSelect.innerHTML = "";
        voiceSelect.add(new Option("Default Voice", ""));
        voices.forEach((v, i) => voiceSelect.add(new Option(v.name + " (" + v.lang + ")", i)));
    }

    if (voiceSelect && window.speechSynthesis) {
        loadVoices();
        window.speechSynthesis.onvoiceschanged = loadVoices;
    }

    function speak(message) {
        window.speechSynthesis.cancel();
        const speech = new SpeechSynthesisUtterance(message);
        if (voiceSelect && voiceSelect.value !== "") {
            speech.voice = voices[Number(voiceSelect.value)];
        }
        if (audioStatus) {
            speech.onstart = () => audioStatus.textContent = "Speaking...";
            speech.onend = () => audioStatus.textContent = "Audio completed.";
        }
        window.speechSynthesis.speak(speech);
    }

    if (speakBtn && textInput) {
        speakBtn.addEventListener("click", function () {
            const message = textInput.value.trim();
            if (message) speak(message);
            else if (audioStatus) audioStatus.textContent = "Please enter some text first.";
        });
    }

    if (pauseBtn) pauseBtn.addEventListener("click", () => window.speechSynthesis.pause());
    if (resumeBtn) resumeBtn.addEventListener("click", () => window.speechSynthesis.resume());
    if (stopBtn) stopBtn.addEventListener("click", () => window.speechSynthesis.cancel());

    if (speakRecognizedBtn) {
        speakRecognizedBtn.addEventListener("click", function () {
            const message = getRecognizedText();
            if (message) speak(message);
            else if (audioStatus) audioStatus.textContent = "No recognised text available yet.";
        });
    }
});

window.clearRecognitionText = function () {
    const output = document.getElementById("recognizedText");
    if (output) output.textContent = PLACEHOLDER;
};

window.goToTextToSpeech = function () {
    const message = getRecognizedText();
    if (message) sessionStorage.setItem("signifyRecognizedText", message);
    window.location.href = "text-to-speech.html";
};

window.copyRecognitionText = function () {
    const text = getRecognizedText();
    if (!text) return alert("No recognized text to copy yet.");
    navigator.clipboard.writeText(text)
        .then(() => alert("Text copied successfully!"))
        .catch(() => alert("Unable to copy text."));
};

let predictionInterval = null;
let lastId = null;

window.showRecognitionMessage = async function () {
    const status = document.getElementById("recognitionStatus");
    try {
        const response = await fetch("/start", { method: "POST" });
        if (!response.ok) throw new Error("server replied " + response.status);

        document.getElementById("cameraFeed").src = "/video?t=" + Date.now();
        status.textContent = "Camera started. Show a sign.";

        clearInterval(predictionInterval);
        lastId = null;
        predictionInterval = setInterval(async () => {
            const data = await (await fetch("/prediction")).json();
            status.textContent = "Status: " + data.status;

            if (lastId !== null && data.id > lastId && data.word) {
                const output = document.getElementById("recognizedText");
                const word = data.word.replaceAll("_", " ");
                if (!getRecognizedText()) output.textContent = "";
                output.append(word + " ");
                window.speechSynthesis.speak(new SpeechSynthesisUtterance(word));
            }
            lastId = data.id;
        }, 500);
    } catch (error) {
        status.textContent = "Could not start: " + error.message;
    }
};

window.stopRecognition = async function () {
    clearInterval(predictionInterval);
    document.getElementById("cameraFeed").removeAttribute("src");
    await fetch("/stop", { method: "POST" });
    document.getElementById("recognitionStatus").textContent = "Recognition stopped.";
};