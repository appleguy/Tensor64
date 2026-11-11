import { tool } from "/Users/tech/.config/opencode/node_modules/@opencode-ai/plugin/dist/tool.js"

export default tool({
  description: "Run the pinned G3 SC64 pilot once; report its result without retrying.",
  args: {},
  async execute() {
    const proc = Bun.spawn(["/usr/bin/python3", "/Volumes/NVM/AI_Coding_Projects/Tensor64/scripts/sc64_run_g3_pilot.py"], {
      stdout: "pipe", stderr: "pipe",
    })
    const [stdout, stderr, exit] = await Promise.all([
      new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited,
    ])
    return `${stdout}${stderr}${exit ? `\nexit ${exit}` : ""}`
  },
})
