import { solveStone } from "./assembly.js";
onmessage = ({ data }) => {
  const pairs = (data.length * (data.length - 1)) / 2; let n = 0;
  postMessage({ result: solveStone(data, { onPair: () => postMessage({ progress: ++n / pairs }) }) });
};
