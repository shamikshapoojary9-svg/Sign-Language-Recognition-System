(() => {
  const btn = document.getElementById("startListening");
  const box = document.getElementById("recognizedText");
  if (!btn || !box) return;

  btn.style.cssText = "display:block;margin:0 0 18px;padding:11px 22px;border:0;border-radius:8px;background:linear-gradient(90deg,#6d3fc0,#3b4fa0);color:#fff;cursor:pointer";
  box.style.cssText = "width:100%;min-height:120px;padding:12px;border-radius:8px;border:1px solid #2f3655;background:#0d1122;color:#fff";

  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    btn.textContent = "Please use Chrome or Edge";
    btn.disabled = true;
    return;
  }

  const rec = new SR();
  rec.lang = "en-IN";
  rec.continuous = true;
  let listening = false;

  rec.onresult = e => {
    for (let i = e.resultIndex; i < e.results.length; i++) {
      box.value += e.results[i][0].transcript.trim() + " ";
    }
  };

  rec.onerror = e => {
    if (e.error === "no-speech") return;
    listening = false;
    alert("Speech error: " + e.error);
  };

  // Chrome stops by itself after silence, so restart until Stop is clicked
  rec.onend = () => {
    if (listening) return rec.start();
    btn.textContent = "Start Listening";
  };

  btn.onclick = () => {
    if (listening) {
      listening = false;
      rec.stop();
    } else {
      listening = true;
      btn.textContent = "Stop Listening";
      rec.start();
    }
  };
})();