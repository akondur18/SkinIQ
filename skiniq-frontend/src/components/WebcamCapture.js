import React, { useRef } from 'react';
import Webcam from "react-webcam";

const WebcamCapture = () => {
  const webcamRef = useRef(null);

  const capture = async () => {
    const screenshot = webcamRef.current.getScreenshot();
    const response = await fetch('http://localhost:5000/predict', {
      method: 'POST',
      body: JSON.stringify({ image: screenshot }),
      headers: { 'Content-Type': 'application/json' }
    });
    const data = await response.json();
    alert(`Prediction: ${data.diagnosis}`);
  };

  return (
    <div>
      <Webcam
        audio={false}
        height={360}
        ref={webcamRef}
        screenshotFormat="image/jpeg"
        width={480}
      />
      <button onClick={capture}>Scan Skin</button>
    </div>
  );
};

export default WebcamCapture;
