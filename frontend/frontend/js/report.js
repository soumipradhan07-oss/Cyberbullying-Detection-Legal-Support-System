function previewImage() {
    const file = document.getElementById("screenshot").files[0];
    const preview = document.getElementById("preview");

    if (file) {
        preview.src = URL.createObjectURL(file);
        preview.style.display = "block";
    } else {
        preview.style.display = "none";
    }
}

function submitComplaint() {
    const formData = new FormData();
    formData.append("name", document.getElementById("name").value.trim());
    formData.append("platform", document.getElementById("platform").value);
    formData.append("complaint", document.getElementById("complaintText").value.trim());

    const screenshotFile = document.getElementById("screenshot").files[0];
    if (screenshotFile) {
        formData.append("screenshot", screenshotFile);
    }

    fetch("/api/report", {
        method: "POST",
        body: formData
    })
    .then(async (res) => {
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || "Error submitting complaint");
        }
        return data;
    })
    .then((data) => {
        alert("Complaint submitted successfully");
        console.log(data);
    })
    .catch((err) => {
        alert(err.message);
    });
}