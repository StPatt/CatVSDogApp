const form = document.getElementById("uploadForm");
const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const result = document.getElementById("result");
const submitButton = document.getElementById("submitButton");

const MAX_FILE_SIZE = 5 * 1024 * 1024;

let previewUrl = null;

// Display the selected image.
imageInput.addEventListener("change", function () {

    const file = imageInput.files[0];

    result.textContent = "";
    result.className = "";

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }

    preview.hidden = true;

    if (!file) {
        return;
    }

    if (file.size > MAX_FILE_SIZE) {
        result.textContent = "File exceeds the 5 MB limit.";
        result.className = "error";
        imageInput.value = "";
        return;
    }

    if (!["image/jpeg", "image/png"].includes(file.type)) {
        result.textContent = "Only JPEG and PNG are supported.";
        result.className = "error";
        imageInput.value = "";
        return;
    }

    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
});


// Send the selected image to the Flask server.
form.addEventListener("submit", async function (event) {

    event.preventDefault();

    const file = imageInput.files[0];

    if (!file) {
        result.textContent = "Please select an image.";
        result.className = "error";
        return;
    }

    const formData = new FormData();
    formData.append("image", file);

    result.textContent = "Classifying image...";
    result.className = "";

    submitButton.disabled = true;
    imageInput.disabled = true;

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const type = response.headers.get("content-type") || "";

        if (!type.includes("application/json")) {
            throw new Error("Unexpected server response.");
        }

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.error || "Classification failed."
            );
        }

        result.textContent =
            `Prediction: ${data.label} | ` +
            `Confidence: ${data.confidence}%`;

        result.className = "success";

    } catch (error) {

        result.textContent = error.message;
        result.className = "error";

    } finally {

        submitButton.disabled = false;
        imageInput.disabled = false;

    }
});