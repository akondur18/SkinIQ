import React, { useRef, useState } from "react";
import Webcam from "react-webcam";
import axios from "axios";
import "./App.css"; // make sure to import the CSS file

function App() {
  const webcamRef = useRef(null);
  const [loading, setLoading] = useState(false);
  const [diagnosis, setDiagnosis] = useState("");

  const capture = async () => {
    const imageSrc = webcamRef.current.getScreenshot();

    if (!imageSrc) {
      alert("Could not capture image from webcam.");
      return;
    }

    setLoading(true);
    setDiagnosis("");

    try {
      const response = await axios.post("http://127.0.0.1:5000/diagnose", {
        image: imageSrc,
      });

      setDiagnosis(response.data.diagnosis);
    } catch (error) {
      console.error("❌ Error diagnosing skin:", error);
      alert("There was an error processing the diagnosis. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <h1 className="title">SkinIQ</h1>

      <div className="webcam-container">
        <Webcam
          audio={false}
          ref={webcamRef}
          screenshotFormat="image/jpeg"
          className="webcam"
        />

        <button
          onClick={capture}
          disabled={loading}
          className={`scan-button ${loading ? "loading" : ""}`}
        >
          {loading ? "Scanning..." : "Scan Skin"}
        </button>

        {diagnosis && (
          <div className="diagnosis">
            ✅ <strong>Diagnosis:</strong> {diagnosis}
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
