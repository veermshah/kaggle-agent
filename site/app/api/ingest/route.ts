import { handleIngest } from "@/lib/ingest";
import { saveSnapshot } from "@/lib/store";

export function POST(request: Request) {
  return handleIngest(request, { token: process.env.INGEST_TOKEN, save: saveSnapshot });
}
