/**
 * News Aggregator MCP Server
 *
 * Fetches and scores news from RSS feeds for event-driven trading signals.
 * Free sources: Reuters, AP News, BBC, CNBC.
 */

import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import Parser from "rss-parser";

const parser = new Parser();

const RSS_FEEDS = {
  reuters: "https://feeds.reuters.com/reuters/topNews",
  ap: "https://rsshub.app/apnews/topics/apf-topnews",
  bbc: "http://feeds.bbci.co.uk/news/rss.xml",
  cnbc: "https://www.cnbc.com/id/100003114/device/rss/rss.html",
};

const server = new Server(
  { name: "news-aggregator", version: "0.1.0" },
  { capabilities: { tools: {} } }
);

server.setRequestHandler("tools/list", async () => ({
  tools: [
    {
      name: "get_latest_news",
      description: "Fetch latest news headlines from major sources",
      inputSchema: {
        type: "object",
        properties: {
          source: {
            type: "string",
            enum: Object.keys(RSS_FEEDS),
            description: "News source",
          },
          limit: {
            type: "number",
            description: "Max items to return",
            default: 10,
          },
        },
      },
    },
    {
      name: "search_news",
      description: "Search news for keywords relevant to a market",
      inputSchema: {
        type: "object",
        properties: {
          keywords: {
            type: "array",
            items: { type: "string" },
            description: "Keywords to search for",
          },
        },
        required: ["keywords"],
      },
    },
  ],
}));

server.setRequestHandler("tools/call", async (request) => {
  const { name, arguments: args } = request.params;

  switch (name) {
    case "get_latest_news": {
      const source = args.source || "reuters";
      const limit = args.limit || 10;
      const url = RSS_FEEDS[source];

      if (!url) {
        return {
          content: [{ type: "text", text: `Unknown source: ${source}` }],
        };
      }

      try {
        const feed = await parser.parseURL(url);
        const items = feed.items.slice(0, limit).map((item) => ({
          title: item.title,
          link: item.link,
          pubDate: item.pubDate,
          snippet: item.contentSnippet?.slice(0, 200),
        }));

        return {
          content: [{ type: "text", text: JSON.stringify(items, null, 2) }],
        };
      } catch (error) {
        return {
          content: [
            { type: "text", text: `Feed fetch error: ${error.message}` },
          ],
        };
      }
    }

    case "search_news": {
      const keywords = args.keywords || [];
      const results = [];

      for (const [source, url] of Object.entries(RSS_FEEDS)) {
        try {
          const feed = await parser.parseURL(url);
          for (const item of feed.items) {
            const text =
              `${item.title} ${item.contentSnippet || ""}`.toLowerCase();
            if (keywords.some((kw) => text.includes(kw.toLowerCase()))) {
              results.push({
                source,
                title: item.title,
                link: item.link,
                pubDate: item.pubDate,
              });
            }
          }
        } catch {
          // Skip failed feeds
        }
      }

      return {
        content: [{ type: "text", text: JSON.stringify(results, null, 2) }],
      };
    }

    default:
      throw new Error(`Unknown tool: ${name}`);
  }
});

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
  console.error("News Aggregator MCP server running");
}

main().catch(console.error);
