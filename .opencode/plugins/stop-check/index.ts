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
  origin?: string
  handback?: boolean
  final?: boolean
}

interface Marked {
  metadata?: Record<string, unknown>
}

interface TurnMessage extends Marked {
  id: string
  type: string
}

const errorText = (cause: unknown) => (cause instanceof Error ? cause.message : String(cause))

const hashID = (origin: string, kind: string) =>
  `msg_${createHash("sha256").update(`${origin}\0${kind}`).digest("hex").slice(0, 32)}`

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

const currentTurn = (messages: readonly TurnMessage[]) => {
  let start = 0
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].type === "idle") {
      start = i + 1
      break
    }
  }
  return messages.slice(start)
}

const markOf = (message: Marked, origin: string): TurnMark | undefined => {
  const value = message.metadata?.omlxStopCheck
  if (typeof value !== "object" || value === null) return undefined
  const mark = value as TurnMark
  return mark.origin === origin ? mark : undefined
}

export default Plugin.define({
  id: "omlx.stop-check",
  async setup(ctx) {
    const idle = await ctx.session.hook("experimental.idle", async ({ sessionID }) => {
      try {
        const session = await ctx.session.get({ sessionID })
        if (session.parentID || session.time.archived || session.projectID !== ctx.location.project.id) return

        const turn = currentTurn(await ctx.session.context({ sessionID }))
        const origin = turn.find((message) => message.type === "user" || message.type === "synthetic")?.id
        if (!origin) return

        const marks = turn.flatMap((message) => {
          const mark = markOf(message, origin)
          return mark ? [mark] : []
        })
        if (marks.some((mark) => mark.final)) return
        const handbacks = marks.filter((mark) => mark.handback).length

        let verdict: Verdict
        try {
          verdict = await runStopCheck()
        } catch (cause) {
          verdict = {
            decision: "block",
            reason: `Stop validation could not run: ${errorText(cause)}`,
          }
        }

        if (verdict.decision !== "block" || !verdict.reason) return

        if (handbacks >= maxHandbacks) {
          await ctx.session.synthetic({
            id: hashID(origin, "final"),
            metadata: { omlxStopCheck: { origin, final: true } },
            sessionID,
            text: `Stop validation still had findings after ${maxHandbacks} hand-backs. OpenCode stopped retrying to avoid a loop. Run the checks manually and fix the remaining findings before continuing.`,
          })
          return
        }

        await ctx.session.synthetic({
          id: hashID(origin, `handback-${handbacks + 1}`),
          metadata: { omlxStopCheck: { origin, handback: true } },
          sessionID,
          text: verdict.reason,
        })
      } catch (cause) {
        console.error(`omlx stop check failed for ${sessionID}: ${errorText(cause)}`)
      }
    })

    return async () => {
      await idle.dispose()
    }
  },
})
