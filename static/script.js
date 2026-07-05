const form = document.getElementById("predictionForm");
const resultCard = document.getElementById("resultCard");
const predictionResult = document.getElementById("predictionResult");

// Helper function to get values from checked checkboxes
function getCheckedValues(inputName) {
    const checkboxes = document.querySelectorAll(`input[name="${inputName}"]:checked`);
    return Array.from(checkboxes).map(cb => cb.value);
}

form.addEventListener("submit", async function (e) {
    e.preventDefault();

    resultCard.style.display = "block";
    predictionResult.innerHTML = `
        <div class="loading"></div>
        <p>Predicting...</p>
    `;

    const data = {
        release_date: document.getElementById("release_date").value,
        required_age: Number(document.getElementById("required_age").value),
        price: Number(document.getElementById("price").value),
        dlc_count: Number(document.getElementById("dlc_count").value),
        windows: document.getElementById("windows").checked,
        mac: document.getElementById("mac").checked,
        linux: document.getElementById("linux").checked,
        achievements: Number(document.getElementById("achievements").value),
        developers: document.getElementById("developers").value,
        publishers: document.getElementById("publishers").value,
        supported_languages: getCheckedValues("supported_languages"),
        full_audio_languages: getCheckedValues("full_audio_languages"),
        categories: getCheckedValues("categories"),
        genres: getCheckedValues("genres")
    };

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        console.log(result);

        setTimeout(() => {

            if (result.error) {

                predictionResult.innerHTML = `
                    <h2 class="failure">Prediction Error</h2>
                    <p>${result.error}</p>
                `;

            }
            else if (result.prediction === "Hit") {

                predictionResult.innerHTML = `
                    <h1 class="success">🏆 Hit</h1>
                `;

            }
            else if (result.prediction === "Average") {

                predictionResult.innerHTML = `
                    <h1 class="info">⭐ Average</h1>
                `;

            }
            else {

                predictionResult.innerHTML = `
                    <h1 class="failure">❌ Flop</h1>
                `;

            }

        }, 800);

    }
    catch (error) {

        predictionResult.innerHTML = `
            <h2 class="failure">Server Error</h2>
            <p>Make sure your Python backend is running!</p>
            <p style="font-size:14px;margin-top:10px;">${error}</p>
        `;

    }

    });