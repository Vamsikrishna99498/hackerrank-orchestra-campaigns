# Diagrams: data, cutoff, scoring, evaluator

## 1. How the files connect (schema / ER)

```mermaid
erDiagram
    MARKETING_REQUESTS ||--|| CAMPAIGN_BRIEF : "campaign_id"
    MARKETING_REQUESTS ||--o{ CASE_SCOPES : "case_id"
    CASE_SCOPES ||--o{ DELIVERY_REPORT : "scope_id"
    ADS ||--o{ DELIVERY_REPORT : "ad_id"
    CASE_SCOPES ||--o{ AD_LIMITS : "scope_id"
    ADS ||--o{ AD_LIMITS : "ad_id"
    DELIVERY_REPORT ||--o{ OUTCOME_REPORTS : "delivery_id"
    DELIVERY_REPORT ||--o{ SECONDARY_REPORTS : "delivery_id"
    DELIVERY_REPORT ||--o{ AB_TESTS : "delivery_id"
    DELIVERY_REPORT ||--o{ VIDEO_SEGMENT_METRICS : "delivery_id"
    ADS }o--|| MEDIA_FILES : "media_path"

    MARKETING_REQUESTS {
        string case_id PK
        string campaign_id FK
        string question "free text, carries rules"
        date as_of "evidence cutoff"
        date decision_deadline
        int budget_usd
        string objective "cost_per_outcome | net_value | max_confirmed_outcomes"
        string success_event "matches outcome_reports.event"
        string secondary_metric "matches secondary_reports.metric"
        string secondary_operator "<= or >="
        int secondary_limit_pct
    }
    CAMPAIGN_BRIEF {
        string campaign_id "campaign_briefs/brand.md"
        text goal_audience_outcome_budget
    }
    CASE_SCOPES {
        string scope_id PK
        string case_id FK
        string region_audience_platform_language
        bool eligible "0 = may not fund"
        float max_spend_usd "scope cap"
    }
    ADS {
        string ad_id PK
        string campaign_id
        string ad_copy
        string cta
        string media_path "jpg or mp4, may list several"
        string ad_source "campaign or peer"
    }
    AD_LIMITS {
        string limit_id PK
        string scope_id FK
        string ad_id FK
        float max_spend_usd "ad cap in that scope"
        float remaining_capacity
        date effective_on
        string reason
    }
    DELIVERY_REPORT {
        string delivery_id PK
        string scope_id FK
        string ad_id FK
        date delivery_date
        int impressions
        int clicks
        int video_starts
        float spend_usd
    }
    OUTCOME_REPORTS {
        string report_id PK
        string delivery_id FK
        string event "funnel step or qualifying outcome"
        string stage "funnel | outcome"
        float count
        date reported_on
        date settles_on
        string measurement_definition "says if it counts"
    }
    SECONDARY_REPORTS {
        string report_id PK
        string delivery_id FK
        string metric
        float numerator "null = pending"
        int denominator
        int window_days
        date reported_on
        date settles_on
    }
    AB_TESTS {
        string comparison_id
        string arm_id
        string delivery_id FK
        string changed_element
        string held_fixed
    }
    VIDEO_SEGMENT_METRICS {
        string segment_report_id PK
        string delivery_id FK
        int segment_start_ms
        int segment_end_ms
        int playbacks_at_start
        int playbacks_at_end
        int cta_clicks
    }
```

## 2. What "evidence cutoff" (`as_of`) means

```mermaid
flowchart LR
    R["Report row"] --> Q1{"reported_on <= as_of?"}
    Q1 -- "no" --> X1["Not visible yet: ignore it"]
    Q1 -- "yes" --> Q2{"Is the value final?<br/>settles_on empty or <= as_of<br/>and numerator present"}
    Q2 -- "no" --> P["status = pending / partial_window<br/>cannot prove the limit is met<br/>meets_limit = null"]
    Q2 -- "yes" --> Q3{"measurement_definition says<br/>placeholder / planning attribution /<br/>review open / partial export?"}
    Q3 -- "yes" --> U["Not the signed result:<br/>do not use as the outcome"]
    Q3 -- "no" --> Q4{"Newer signed snapshot<br/>by as_of?"}
    Q4 -- "yes" --> N["Use the newer snapshot"]
    Q4 -- "no" --> OK["status = confirmed: use it"]
```

```
timeline:  delivery ──► report published ──► as_of (decision) ──► report settles
                          reported_on          ^ cutoff            settles_on
 case_01 Seattle text uninstall rate: numerator empty, settles Jun 8, after the decision
 => pending => cannot count as passing => no money to that ad
```

## 3. How a request turns into a plan (and how it is judged)

```mermaid
flowchart TD
    REQ["Request row<br/>budget, objective,<br/>success_event, secondary limit"] --> SC["Scopes for the case<br/>drop eligible=0"]
    SC --> DEL["Deliveries<br/>(ad x scope), as_of filtered"]
    DEL --> OUT["Qualifying outcomes<br/>matching success_event"]
    DEL --> SEC["Secondary counts<br/>numerator / denominator"]
    OUT --> M["Primary metric<br/>cost per outcome = spend / outcomes<br/>or net value"]
    SEC --> L["Secondary check<br/>meets_limit true / false / null"]
    M --> D{"Pass limit AND<br/>best primary?"}
    L --> D
    D --> CAP["Cap by scope max_spend_usd<br/>and ad_limits"]
    CAP --> ALLOC["allocations_json<br/>sum <= budget<br/>rest = unallocated"]
    ALLOC --> EXTRA["creative recs + A/B tests<br/>+ evidence refs + rationale"]
    EXTRA --> OUTCSV["output.csv row"]
```

## 4. The evaluator

```mermaid
flowchart TD
    ROW["output.csv row"] --> E["Evidence checks<br/>brief + scope retrieved?<br/>cited IDs exist and visible at as_of?<br/>right success_event rows?"]
    ROW --> RS["Reasoning checks<br/>recompute cost / rate from raw rows<br/>claims vs data, test design,<br/>cost and timing if given"]
    ROW --> DC["Decision checks<br/>sum alloc + unallocated = budget<br/>scope and ad caps respected<br/>no ineligible scope<br/>no funding when meets_limit is false or null<br/>objective followed"]
    E --> V["One verdict per case_id<br/>evaluation.md"]
    RS --> V
    DC --> V
    SAMPLE["37 sample plans<br/>(calibration only)"] -.-> RS
    SAMPLE -.-> DC
    LLM["LLM judge<br/>for creative and test claims"] --> RS
    V --> USAGE["usage_report.md<br/>tokens and cost"]
```
