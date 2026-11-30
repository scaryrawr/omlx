import { execFile } from "node:child_process"
import { createHash } from "node:crypto"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { promisify } from "node:util"

import { Plugin } from "@opencode/plugin"

const execFileAsync = promisify(execFile)
const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..")
const scriptPath = path.join(repoRoot, ".github", "hooks", "stop_check.py")
const maxHandbacks = 3
const timeoutMs = 200_000

interface Verdict {
  decision?: string
  reason?: string
}

interface TurnMark {
  omlxStopCheck?: { origin?: string }
}

const errorText = (cause: unknown) =>
  cause instanceof Error ? cause.message : String(cause)

const hashID = (eventID: string, kind: string) =>
  `msg_${createHash("sha256").update(`${eventID}\0${kind}`).digest("hex").slice(0, 32)}`

const runStopCheck = async (): Promise<Verdict> => {
  const { stdout } = await execFileAsync(
    "uv",
    ["run", "--no-sync", "--python", "3.12", "python", scriptPath],
    {
      cwd: repoRoot,
      encoding: "utf8",
      env: { ...process.env, UV_OFFLINE: "1", UV_PYTHON_DOWNLOADS: "never" },
      maxBuffer: 4 * 1024 * 1024,
      timeout: timeoutMs,
    },
  )
  return JSON.parse(stdout.trim()) as Verdict
}

export default Plugin.define({
  id: "omlx.stop-check",
  async setup(ctx) {
    const controller = new AbortController()
    const stepped = new Set<string>()
    const seen = new Set<string>()
    const originKey = (sessionID: string) => `omlx-stop-check/origin/${sessionID}`
    const countKey = (sessionID: string, origin: string) =>
      `omlx-stop-check/count/${sessionID}/${origin}`

    const prompt = await ctx.session.hook(
      "prompt",
      async ({ sessionID, messageID, metadata }) => {
        const mark = metadata as TurnMark | undefined
        if (mark?.omlxStopCheck?.origin) return
        await ctx.storage.set(originKey(sessionID), messageID)
        await ctx.storage.set(countKey(sessionID, messageID), 0)
      },
    )

    void (async () => {
      for await (const event of ctx.event.subscribe({
        signal: controller.signal,
        types: [
          "session.execution.started",
          "session.step.ended",
          "session.execution.succeeded",
          "session.execution.failed",
          "session.execution.interrupted",
        ],
      })) {
        const { sessionID } = event.data

        if (event.type === "session.execution.started") {
          stepped.delete(sessionID)
          continue
        }
        if (event.type === "session.step.ended") {
          stepped.add(sessionID)
          continue
        }
        if (event.type !== "session.execution.succeeded") {
          stepped.delete(sessionID)
          continue
        }
        if (!stepped.delete(sessionID)) continue

        const eventID = String(event.id)
        if (seen.has(eventID)) continue
        seen.add(eventID)

        try {
          const session = await ctx.session.get({ sessionID })
          if (
            session.parentID ||
            session.time.archived ||
            session.projectID !== ctx.location.project.id
          ) {
            continue
          }

          const origin = await ctx.storage.get(originKey(sessionID))
          if (typeof origin !== "string") continue
          const storedCount = await ctx.storage.get(countKey(sessionID, origin))
          const handbacks = typeof storedCount === "number" ? storedCount : 0

          let verdict: Verdict
          try {
            verdict = await runStopCheck()
          } catch (cause) {
            verdict = {
              decision: "block",
              reason: `Stop validation could not run: ${errorText(cause)}`,
            }
          }

          if ((await ctx.storage.get(originKey(sessionID))) !== origin) continue

          if (verdict.decision !== "block" || !verdict.reason) {
            await ctx.storage.set(countKey(sessionID, origin), 0)
            continue
          }

          if (handbacks >= maxHandbacks) {
            await ctx.session.synthetic({
              description: "Stop validation still failing",
              resume: false,
              sessionID,
              text: `Stop validation still had findings after ${maxHandbacks} hand-backs. OpenCode stopped retrying to avoid a loop. Run the checks manually and fix the remaining findings before continuing.`,
            })
            continue
          }

          await ctx.storage.set(countKey(sessionID, origin), handbacks + 1)
          if ((await ctx.storage.get(originKey(sessionID))) !== origin) continue
          await ctx.session.prompt({
            delivery: "queue",
            id: hashID(eventID, "handback"),
            metadata: { omlxStopCheck: { origin } },
            sessionID,
            text: verdict.reason,
          })
        } catch (cause) {
          console.error(`omlx stop check failed for ${sessionID}: ${errorText(cause)}`)
        }
      }
    })()

    return async () => {
      controller.abort()
      await prompt.dispose()
    }
  },
})
