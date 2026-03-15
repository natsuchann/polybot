use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// An event from the Polymarket Data API containing related markets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataEvent {
    pub event_id: String,
    pub title: String,
    pub slug: String,
    pub markets: Vec<DataEventMarket>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataEventMarket {
    pub condition_id: String,
    pub question: String,
    pub neg_risk: bool,
    pub neg_risk_market_id: Option<String>,
}

/// Index that maps markets to events and tracks NegRisk groups.
pub struct EventIndex {
    events: HashMap<String, DataEvent>,
    /// condition_id -> event_id
    market_to_event: HashMap<String, String>,
    /// neg_risk_market_id -> [condition_id]
    negrisk_groups: HashMap<String, Vec<String>>,
}

impl EventIndex {
    /// Constructs the index from a list of events.
    pub fn build(events: Vec<DataEvent>) -> Self {
        let mut event_map = HashMap::with_capacity(events.len());
        let mut market_to_event = HashMap::new();
        let mut negrisk_groups: HashMap<String, Vec<String>> = HashMap::new();

        for event in events {
            for market in &event.markets {
                market_to_event.insert(market.condition_id.clone(), event.event_id.clone());

                if market.neg_risk
                    && let Some(ref nr_id) = market.neg_risk_market_id {
                        negrisk_groups
                            .entry(nr_id.clone())
                            .or_default()
                            .push(market.condition_id.clone());
                    }
            }
            event_map.insert(event.event_id.clone(), event);
        }

        Self {
            events: event_map,
            market_to_event,
            negrisk_groups,
        }
    }

    /// Returns the event with the given ID.
    pub fn get_event(&self, event_id: &str) -> Option<&DataEvent> {
        self.events.get(event_id)
    }

    /// Returns the event that contains the market with the given condition_id.
    pub fn get_event_for_market(&self, condition_id: &str) -> Option<&DataEvent> {
        let event_id = self.market_to_event.get(condition_id)?;
        self.events.get(event_id)
    }

    /// Returns the other markets in the same event (excluding the given condition_id).
    pub fn get_sibling_markets(&self, condition_id: &str) -> Vec<&str> {
        let event = match self.get_event_for_market(condition_id) {
            Some(e) => e,
            None => return Vec::new(),
        };

        event
            .markets
            .iter()
            .filter(|m| m.condition_id != condition_id)
            .map(|m| m.condition_id.as_str())
            .collect()
    }

    /// Returns all condition_ids in the given NegRisk group.
    pub fn get_negrisk_group(&self, neg_risk_id: &str) -> Vec<&str> {
        match self.negrisk_groups.get(neg_risk_id) {
            Some(ids) => ids.iter().map(|s| s.as_str()).collect(),
            None => Vec::new(),
        }
    }

    /// Returns true if the market with the given condition_id is a NegRisk market.
    pub fn is_negrisk(&self, condition_id: &str) -> bool {
        let event = match self.get_event_for_market(condition_id) {
            Some(e) => e,
            None => return false,
        };

        event
            .markets
            .iter()
            .any(|m| m.condition_id == condition_id && m.neg_risk)
    }

    /// Returns the number of events in the index.
    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    /// Returns the total number of markets across all events.
    pub fn market_count(&self) -> usize {
        self.market_to_event.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_market(
        condition_id: &str,
        question: &str,
        neg_risk: bool,
        neg_risk_market_id: Option<&str>,
    ) -> DataEventMarket {
        DataEventMarket {
            condition_id: condition_id.to_string(),
            question: question.to_string(),
            neg_risk,
            neg_risk_market_id: neg_risk_market_id.map(|s| s.to_string()),
        }
    }

    fn make_event(event_id: &str, title: &str, markets: Vec<DataEventMarket>) -> DataEvent {
        DataEvent {
            event_id: event_id.to_string(),
            title: title.to_string(),
            slug: title.to_lowercase().replace(' ', "-"),
            markets,
        }
    }

    #[test]
    fn build_with_empty_events() {
        let index = EventIndex::build(vec![]);
        assert_eq!(index.event_count(), 0);
        assert_eq!(index.market_count(), 0);
        assert!(index.get_event("nonexistent").is_none());
        assert!(index.get_event_for_market("nonexistent").is_none());
        assert!(index.get_sibling_markets("nonexistent").is_empty());
        assert!(index.get_negrisk_group("nonexistent").is_empty());
        assert!(!index.is_negrisk("nonexistent"));
    }

    #[test]
    fn build_single_event_multiple_markets() {
        let event = make_event(
            "evt-1",
            "US Election Winner",
            vec![
                make_market("cond-a", "Will candidate A win?", false, None),
                make_market("cond-b", "Will candidate B win?", false, None),
                make_market("cond-c", "Will candidate C win?", false, None),
            ],
        );

        let index = EventIndex::build(vec![event]);

        assert_eq!(index.event_count(), 1);
        assert_eq!(index.market_count(), 3);

        let evt = index.get_event("evt-1").unwrap();
        assert_eq!(evt.title, "US Election Winner");
        assert_eq!(evt.markets.len(), 3);

        let evt_for_market = index.get_event_for_market("cond-b").unwrap();
        assert_eq!(evt_for_market.event_id, "evt-1");
    }

    #[test]
    fn sibling_market_lookup() {
        let event = make_event(
            "evt-1",
            "Election",
            vec![
                make_market("cond-a", "A wins?", false, None),
                make_market("cond-b", "B wins?", false, None),
                make_market("cond-c", "C wins?", false, None),
            ],
        );

        let index = EventIndex::build(vec![event]);

        let siblings = index.get_sibling_markets("cond-a");
        assert_eq!(siblings.len(), 2);
        assert!(siblings.contains(&"cond-b"));
        assert!(siblings.contains(&"cond-c"));
        assert!(!siblings.contains(&"cond-a"));

        let siblings_b = index.get_sibling_markets("cond-b");
        assert_eq!(siblings_b.len(), 2);
        assert!(siblings_b.contains(&"cond-a"));
        assert!(siblings_b.contains(&"cond-c"));

        // Unknown market returns empty
        assert!(index.get_sibling_markets("cond-unknown").is_empty());
    }

    #[test]
    fn negrisk_group_lookup() {
        let event = make_event(
            "evt-nr",
            "NegRisk Event",
            vec![
                make_market("cond-x", "Outcome X?", true, Some("nr-group-1")),
                make_market("cond-y", "Outcome Y?", true, Some("nr-group-1")),
                make_market("cond-z", "Outcome Z?", true, Some("nr-group-1")),
            ],
        );

        let index = EventIndex::build(vec![event]);

        let group = index.get_negrisk_group("nr-group-1");
        assert_eq!(group.len(), 3);
        assert!(group.contains(&"cond-x"));
        assert!(group.contains(&"cond-y"));
        assert!(group.contains(&"cond-z"));

        // Unknown group returns empty
        assert!(index.get_negrisk_group("nr-nonexistent").is_empty());
    }

    #[test]
    fn is_negrisk_for_negrisk_and_non_negrisk_markets() {
        let events = vec![
            make_event(
                "evt-nr",
                "NegRisk Event",
                vec![
                    make_market("cond-nr-a", "NR outcome A?", true, Some("nr-group-1")),
                    make_market("cond-nr-b", "NR outcome B?", true, Some("nr-group-1")),
                ],
            ),
            make_event(
                "evt-plain",
                "Plain Event",
                vec![make_market("cond-plain", "Plain outcome?", false, None)],
            ),
        ];

        let index = EventIndex::build(events);

        assert!(index.is_negrisk("cond-nr-a"));
        assert!(index.is_negrisk("cond-nr-b"));
        assert!(!index.is_negrisk("cond-plain"));
        assert!(!index.is_negrisk("cond-nonexistent"));
    }
}
