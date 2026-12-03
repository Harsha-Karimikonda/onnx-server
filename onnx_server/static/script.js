const form = document.getElementById('predictionForm');
const imageInput = document.getElementById('imageFile');
const preview = document.getElementById('imagePreview');
const button = document.getElementById('predictBtn');
const result = document.getElementById('result');
const modelVersion = document.getElementById('modelVersion');
let previewUrl;

imageInput.addEventListener('change', () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const file = imageInput.files[0];
    previewUrl = file ? URL.createObjectURL(file) : undefined;
    if (previewUrl) preview.src = previewUrl;
    else preview.removeAttribute('src');
    preview.hidden = !previewUrl;
    result.textContent = '';
    modelVersion.hidden = true;
});

form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const file = imageInput.files[0];
    if (!file) return;
    if (file.size > 8 * 1024 * 1024) {
        result.textContent = 'Choose an image smaller than 8 MiB.';
        return;
    }
    result.textContent = 'Predicting…';
    modelVersion.hidden = true;
    button.disabled = true;
    imageInput.disabled = true;
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {'Content-Type': file.type || 'application/octet-stream'},
            body: file,
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Prediction failed');
        const confidence = new Intl.NumberFormat(undefined, {
            style: 'percent',
            maximumFractionDigits: 1,
        }).format(data.confidence);
        result.textContent = `${data.predicted_label} (${confidence} confidence)`;
        modelVersion.textContent = `Model: ${data.model_version}`;
        modelVersion.hidden = false;
    } catch (error) {
        result.textContent = error.message;
    } finally {
        button.disabled = false;
        imageInput.disabled = false;
    }
});
