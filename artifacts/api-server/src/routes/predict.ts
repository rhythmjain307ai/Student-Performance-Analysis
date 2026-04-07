import { Router } from "express";
import { spawn } from "child_process";
import path from "path";

const predictRouter = Router();

predictRouter.post("/predict", (req, res) => {
  const input = req.body;

  const scriptPath = path.resolve(
    __dirname,
    "../../../student_performance_analysis/predict.py"
  );

  const py = spawn("python3", [scriptPath]);

  let stdout = "";
  let stderr = "";

  py.stdout.on("data", (data) => {
    stdout += data.toString();
  });

  py.stderr.on("data", (data) => {
    stderr += data.toString();
  });

  py.on("close", (code) => {
    if (code !== 0) {
      req.log.error({ stderr }, "Prediction script failed");
      res.status(500).json({ error: stderr || "Prediction failed" });
      return;
    }
    try {
      const result = JSON.parse(stdout.trim());
      res.json(result);
    } catch {
      req.log.error({ stdout }, "Failed to parse prediction output");
      res.status(500).json({ error: "Invalid response from prediction model" });
    }
  });

  py.stdin.write(JSON.stringify(input));
  py.stdin.end();
});

export default predictRouter;
