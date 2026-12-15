'use strict';
const byId = id => document.getElementById(id);
const overlay = byId('overlay');
const results = byId('results');
const isLive = document.body.dataset.page === 'webcam';
const action = byId(isLive ? 'toggle' : 'scan');
let ready = false;
let photo = null;
let currentRequest;

function notify(text, error = false) {
  byId('status').textContent = text;
  byId('status').classList.toggle('error', error);
}

function clearResults() {
  overlay.hidden = true;
  results.textContent = isLive ? 'Kết quả sẽ cập nhật khi bật webcam.' : 'Chọn ảnh rồi bấm “Quét ảnh” để xem kết quả.';
}

async function checkModel() {
  action.disabled = true;
  byId('retry').hidden = true;
  notify('Đang kiểm tra mô hình…');
  try {
    const response = await fetch('/api/status', {signal: AbortSignal.timeout(12000)});
    const data = await response.json();
    ready = data.ready;
    notify(ready ? '' : data.message, !ready);
  } catch {
    ready = false;
    notify('Mất kết nối. Hãy mở Chay_web.bat rồi thử lại.', true);
  }
  byId('retry').hidden = ready;
  action.disabled = !ready || (!isLive && !photo);
}

async function predict(image, aligned) {
  const form = new FormData();
  form.append('image', image, image.name || 'frame.jpg');
  form.append('aligned', String(aligned));
  currentRequest = new AbortController();
  const request = currentRequest;
  const timer = setTimeout(() => request.abort(), 15000);
  try {
    const response = await fetch('/api/predict', {method:'POST', body:form, signal:request.signal});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Không thể phân tích ảnh.');
    return data;
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('Quá thời gian xử lý. Hãy thử lại.');
    if (error instanceof TypeError) throw new Error('Không kết nối được máy chủ. Hãy kiểm tra Chay_web.bat.');
    throw error;
  } finally {
    clearTimeout(timer);
    if (request === currentRequest) currentRequest = null;
  }
}

const percent = value => (100 * value).toFixed(1).replace('.', ',') + '%';
function render(data) {
  overlay.width = data.width;
  overlay.height = data.height;
  overlay.hidden = false;
  const ctx = overlay.getContext('2d');
  results.replaceChildren();
  if (!data.faces.length) {
    results.textContent = data.message;
    return;
  }
  const size = Math.max(10, Math.round(data.width / 36));
  ctx.lineWidth = Math.max(2, size / 7);
  ctx.font = 'bold ' + size + 'px sans-serif';
  for (const [i, face] of data.faces.entries()) {
    const [x,y,w,h] = face.box;
    ctx.strokeStyle = '#67ffc2';
    ctx.strokeRect(x,y,w,h);
    ctx.fillStyle = '#67ffc2';
    ctx.fillRect(x,y,size*1.45,size*1.45);
    ctx.fillStyle = '#103e32';
    ctx.fillText(String(i+1),x+size*.4,y+size*1.1);
    const section = document.createElement('section');
    section.className = 'face';
    const title = document.createElement('h3');
    title.textContent = (i+1) + '. ' + face.label_vi + ' · ' + percent(face.score);
    section.append(title);
    data.labels.forEach((label, index) => {
      const row = document.createElement('div');
      row.className = 'score';
      const name = document.createElement('span');
      name.textContent = label;
      const track = document.createElement('div');
      track.className = 'track';
      const bar = document.createElement('i');
      bar.style.width = face.scores[index]*100 + '%';
      track.append(bar);
      const score = document.createElement('b');
      score.textContent = percent(face.scores[index]);
      row.append(name, track, score);
      section.append(row);
    });
    results.append(section);
  }
}

function setupPhoto() {
  const input = byId('file');
  const preview = byId('preview');
  const stage = byId('stage');
  const aligned = byId('aligned');
  let version = 0;
  let url;
  function reset() {
    version++;
    currentRequest?.abort();
    clearResults();
    notify('');
    action.disabled = !ready || !photo;
  }
  async function choose(file) {
    if (!file) return;
    photo = null;
    reset();
    const id = version;
    if (url) URL.revokeObjectURL(url);
    preview.hidden = true;
    byId('drop').hidden = false;
    if (!['image/jpeg','image/png'].includes(file.type) || file.size > 5*1024*1024) {
      notify('Vui lòng chọn ảnh JPG hoặc PNG tối đa 5 MB.',true);
      return;
    }
    url = URL.createObjectURL(file);
    preview.src = url;
    try {
      await preview.decode();
      if (id !== version) return;
      photo = file;
      preview.hidden = false;
      byId('drop').hidden = true;
      action.disabled = !ready;
    } catch {
      if (id === version) notify('Không đọc được ảnh. Hãy chọn tệp khác.',true);
    }
  }
  input.onchange = () => {
    choose(input.files[0]);
    input.value = '';
  };
  byId('change').onclick = () => input.click();
  stage.ondragover = event => {event.preventDefault(); stage.classList.add('drag');};
  stage.ondragleave = () => stage.classList.remove('drag');
  stage.ondrop = event => {
    event.preventDefault();
    stage.classList.remove('drag');
    choose(event.dataTransfer.files[0]);
  };
  aligned.onchange = reset;
  action.onclick = async () => {
    const id = version;
    action.disabled = true;
    clearResults();
    notify('Đang quét ảnh…');
    try {
      const data = await predict(photo, aligned.checked);
      if (id !== version) return;
      render(data);
      notify(data.faces.length ? 'Đã phân tích ' + data.faces.length + ' khuôn mặt.' : '');
    } catch (error) {
      if (id === version) notify(error.message,true);
    } finally {
      if (id === version) action.disabled = !ready || !photo;
    }
  };
}

function setupCamera() {
  const video = byId('video');
  const frame = document.createElement('canvas');
  let generation = 0;
  let timer;
  let active = false;
  function stop() {
    generation++;
    active = false;
    clearTimeout(timer);
    currentRequest?.abort();
    video.srcObject?.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    video.hidden = true;
    byId('prompt').hidden = false;
    action.textContent = 'Bật webcam';
    clearResults();
    notify('');
  }
  async function sample(id) {
    if (id !== generation) return;
    try {
      frame.width = video.videoWidth;
      frame.height = video.videoHeight;
      frame.getContext('2d').drawImage(video,0,0);
      const blob = await new Promise(resolve => frame.toBlob(resolve,'image/jpeg',.87));
      if (id !== generation) return;
      if (!blob) throw new Error('Không đọc được khung hình.');
      const data = await predict(blob,false);
      if (id !== generation) return;
      render(data);
      timer = setTimeout(() => sample(id), 350);
    } catch (error) {
      if (id !== generation) return;
      stop();
      notify(error.message, true);
    }
  }
  action.onclick = async () => {
    if (active) return stop();
    const id = ++generation;
    active = true;
    action.textContent = 'Hủy';
    notify('Đang mở webcam…');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video:{facingMode:'user',width:{ideal:640},height:{ideal:480}},audio:false
      });
      if (id !== generation) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      video.srcObject = stream;
      stream.getVideoTracks()[0].onended = () => {
        if (generation === id) {
          stop();
          notify('Webcam đã ngắt kết nối.',true);
        }
      };
      await video.play();
      if (id !== generation) return;
      video.hidden = false;
      byId('prompt').hidden = true;
      action.textContent = 'Tắt webcam';
      notify('');
      results.textContent = 'Đang nhận diện…';
      sample(id);
    } catch (error) {
      if (id !== generation) return;
      stop();
      const messages = {
        NotAllowedError:'Hãy cho phép trang này dùng camera trong cài đặt trình duyệt rồi bật lại.',
        NotFoundError:'Không tìm thấy webcam. Hãy kiểm tra kết nối camera.',
        NotReadableError:'Camera đang bận. Hãy đóng ứng dụng khác đang dùng webcam.'
      };
      notify(messages[error.name] || 'Hãy mở trang trên localhost bằng Chrome hoặc Edge và kiểm tra camera.',true);
    }
  };
  window.addEventListener('pagehide',stop);
  document.addEventListener('visibilitychange',() => {if (document.hidden && active) stop();});
}
clearResults();
if (isLive) setupCamera();
else setupPhoto();
byId('retry').onclick = checkModel;
checkModel();
