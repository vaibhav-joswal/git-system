/** Tiny cross-component event bus (palette → workspace, citation → evidence rail). */

const ASK_EVENT = "docpilot:ask";
const CITE_EVENT = "docpilot:cite";

export function askQuestion(question: string) {
  sessionStorage.setItem("docpilot-pending-question", question);
  window.dispatchEvent(new CustomEvent(ASK_EVENT, { detail: question }));
}

export function onAsk(handler: (question: string) => void) {
  const listener = (event: Event) => handler((event as CustomEvent<string>).detail);
  window.addEventListener(ASK_EVENT, listener);
  return () => window.removeEventListener(ASK_EVENT, listener);
}

export function takePendingQuestion(): string | null {
  const value = sessionStorage.getItem("docpilot-pending-question");
  if (value) sessionStorage.removeItem("docpilot-pending-question");
  return value;
}

export function focusCitation(id: number) {
  window.dispatchEvent(new CustomEvent(CITE_EVENT, { detail: id }));
}

export function onCitationFocus(handler: (id: number) => void) {
  const listener = (event: Event) => handler((event as CustomEvent<number>).detail);
  window.addEventListener(CITE_EVENT, listener);
  return () => window.removeEventListener(CITE_EVENT, listener);
}
