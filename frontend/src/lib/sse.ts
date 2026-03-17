import { bot } from '$lib/stores/bot.svelte';
import { fetchEquity } from '$lib/api';

let eventSource: EventSource | null = null;
let reconnectAttempt = 0;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

export function startSSE() {
    if (eventSource) return;

    reconnectAttempt = 0;
    connect();
}

function connect() {
    if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
    }

    eventSource = new EventSource('/api/events');

    eventSource.onmessage = (e) => {
        const event = JSON.parse(e.data);
        bot.connected = true;
        bot.lastUpdate = new Date();
        reconnectAttempt = 0;

        switch (event.type) {
            case 'Status':
                bot.status = event.data;
                break;
            case 'Positions':
                bot.positions = event.data;
                break;
            case 'Equity':
                bot.equityCurve = [...bot.equityCurve, event.data];
                if (bot.equityCurve.length > 50000) {
                    bot.equityCurve = bot.equityCurve.slice(-25000);
                }
                break;
            case 'Scanner':
                bot.scanner = event.data;
                break;
            case 'Trade':
                break;
        }
    };

    eventSource.onerror = () => {
        bot.connected = false;
        eventSource?.close();
        eventSource = null;

        // Exponential backoff: 1s, 2s, 4s, 8s, max 30s
        const delay = Math.min(1000 * Math.pow(2, reconnectAttempt), 30000);
        reconnectAttempt++;
        reconnectTimer = setTimeout(connect, delay);
    };

    // Load initial equity curve history
    fetchEquity().then(data => { bot.equityCurve = data; }).catch(() => {});
}

export function stopSSE() {
    if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
    }
    eventSource?.close();
    eventSource = null;
    bot.connected = false;
}
