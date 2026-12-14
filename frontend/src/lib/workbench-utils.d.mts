export function getNodeLabel(node: string): string;
export function isTerminalEvent(eventName: string): boolean;
export function isTerminalStatus(status: string): boolean;
export function describeQueryEvent(
  eventName: string,
  data?: Record<string, unknown>,
): string;
