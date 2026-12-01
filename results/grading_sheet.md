# TEST Answerable Grading Sheet (n=23)

## q003 (paraphrase)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0004_00', 'test_file_cl0077_00', 'test_file_annex_p0159_00']`
- **question**: A bank is financially sound at the end of each day but occasionally fails to settle payments on time during the day. Why does this indicate a separate liquidity risk?
- **reference_answer**: Intraday liquidity risk is a distinct risk: inability to manage intraday liquidity may lead to default on payment obligations in time, affecting the bank's own and its counterparties' liquidity, and a failure to settle may be perceived as financial weakness, prompting counterparties to withhold or delay payments (cl. 77). The LCR framework does not include intraday liquidity within its calibration, and the LCR stress scenario does not cover intraday liquidity needs (cl. 83).
- **model_answer**:

The fact that the bank can remain financially sound at the end of each day but still fails to settle payments on time during the day shows that it is experiencing a **separate intraday liquidity risk**.  
- Intraday liquidity risk is defined as the risk that a bank fails to manage its intraday liquidity effectively, leaving it unable to meet payment obligations at the expected time and thereby affecting its own liquidity position and that of other parties. [1]  
- The RBI directions state that intraday liquidity risk is a distinct component of overall liquidity risk management and must be actively managed to meet payment and settlement obligations on a timely basis under both normal and stressed conditions. [2]  
- Principle 8 of the Basel Principles for Liquidity Risk Management explicitly requires banks to actively manage intraday liquidity positions and risks to ensure timely payment and settlement. [4]

GRADE: ____ (correct / partial / wrong)

---

## q004 (paraphrase)
- **gold_chunk_in_top5**: `False`
- **cited_chunk_ids**: `['test_file_annex_p0159_00', 'test_file_annex_p0161_00', 'test_file_cl0088_00', 'test_file_cl0081_00']`
- **question**: A bank holds valuable securities but cannot sell them quickly during a market crisis without incurring significant losses. How could this affect its ability to meet short-term liquidity requirements?
- **reference_answer**: Assets that count as HQLA must be liquid in markets during stress and capable of being easily and immediately converted into cash at little or no loss of value, without large fire-sale discounts (cl. 114). Securities that cannot be monetised like this do not qualify as HQLA, so they cannot be relied on to cover the 30-day stressed net cash outflows.
- **model_answer**:

If the securities that the bank holds cannot be sold quickly without incurring large losses, they do not provide a readily available source of intraday liquidity. During a market crisis the value of those securities may fall, and the bank would be unable to convert them into cash fast enough to meet its payment and settlement obligations. This limits the bank’s ability to meet short‑term liquidity requirements and could trigger liquidity stress scenarios. The RBI directions require banks to maintain a cushion of unencumbered, high‑quality liquid assets and to manage intraday liquidity positions actively, so a lack of liquid securities would impair the bank’s compliance with those requirements.  

[4] [5] [3] [2]

GRADE: ____ (correct / partial / wrong)

---

## q006 (paraphrase)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0251_00', 'test_file_cl0255_00', 'test_file_cl0261_00']`
- **question**: A bank's earnings appear stable, but changes in market interest rates significantly affect the value of its assets and liabilities. Why might examining only its current earnings give an incomplete picture of interest rate risk?
- **reference_answer**: Interest rate risk has two perspectives. The earnings perspective captures the impact on reported profits through Net Interest Income (measured with the Traditional Gap Approach), while the economic value perspective captures the impact on Market Value of Equity / Net Worth through changes in the economic value of rate-sensitive assets, liabilities and off-balance-sheet positions (measured with the Duration Gap Approach). A bank must carry out both analyses (cl. 251).
- **model_answer**:

Examining only a bank’s current earnings (i.e., its Net Interest Income) can give an incomplete picture of interest‑rate risk because earnings capture only the *earnings‑perspective* impact of rate changes.  The *economic‑value perspective*—which looks at how rate movements affect the market value of the bank’s equity (MVE)—is not reflected in earnings alone.  Thus, a bank may appear to have stable earnings while its assets and liabilities are still sensitive to interest‑rate changes that could materially erode its equity value.  

- The RBI directions define IRR from the earnings perspective as the impact on NII and from the economic‑value perspective as the impact on MVE, and require banks to measure both [1].  
- The Traditional Gap Analysis (TGA) measures earnings at risk (EaR) over a one‑year horizon, focusing on NII changes [3].  
- The Duration Gap Approach (DGA) measures the change in MVE (ΔE) due to interest‑rate shocks, capturing the economic‑value impact that earnings alone would miss [4].

GRADE: ____ (correct / partial / wrong)

---

## q007 (paraphrase)
- **gold_chunk_in_top5**: `False`
- **cited_chunk_ids**: `['test_file_annex_p0135_00', 'test_file_annex_p0161_00', 'test_file_cl0050_00']`
- **question**: A bank's liquidity reports show a healthy position, but the information is several days old. Why could relying on these reports expose the bank to unexpected liquidity problems?
- **reference_answer**: The MIS must provide timely and forward-looking information on the liquidity position of the bank and the group, under both normal and stress situations (cl. 15, cl. 49). Stale reports cannot support this and may hide changes in liquidity exposures, especially during stress when more granular and time-sensitive information is needed.
- **model_answer**:

Relying on liquidity reports that are several days old can expose the bank to unexpected liquidity problems because:

* The reports may no longer reflect recent changes in market conditions, funding availability or early‑warning signals that could affect the bank’s liquidity position. The MIS framework requires that liquidity risk reports include early warning indicators and other key information that enable management to assess sensitivity to changes in market conditions [5] [5] [5].
* Liquidity risk management policies mandate that banks actively monitor and manage intraday liquidity positions and conduct regular stress tests to anticipate how stress scenarios would impact available liquidity at the start of the business day. Out‑of‑date data would fail to capture the latest intraday liquidity profile and could lead to inadequate contingency planning [4] [4] [4].
* The RBI directions specify a monthly reporting frequency for certain liquidity information, implying that more frequent updates are needed for timely decision‑making. Reports that are several days old therefore do not meet the required timeliness and may mask emerging liquidity gaps [1] [1].

Because liquidity can change rapidly, outdated reports can give a false sense of security and prevent the bank from taking timely corrective actions, thereby increasing the risk of unexpected liquidity shortfalls.

GRADE: ____ (correct / partial / wrong)

---

## q008 (exact_term)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0088_00']`
- **question**: What are the possible intraday liquidity stress scenarios that a bank should consider?
- **reference_answer**: The illustrative list has four scenarios: (I) stress on a direct participant, (II) stress on a counterparty, (III) stress on a customer bank of a correspondent bank, and (IV) market-wide credit or liquidity stress (cl. 88).
- **model_answer**:

Possible intraday liquidity stress scenarios that a bank should consider are:

1. **Stress on a direct participant** – a bank suffers or is perceived to be suffering from a stress event, leading to counterparty deferral of payments or withdrawal of intraday credit lines, and requiring the bank to fund more of its payments from its own intraday liquidity sources. [1]  
2. **Stress on a counter‑party** – a major counterparty suffers an intraday stress event that prevents it from making payments, causing direct participants and banks using correspondent services to lose access to incoming payments and reducing available intraday liquidity. [1]  
3. **Stress on a customer bank of a correspondent bank** – a customer bank of a correspondent bank suffers a stress event, potentially forcing the bank to prefund its payments or collateralise its intraday credit lines, while other banks may defer payments to the customer bank, further eroding intraday liquidity. [1]  
4. **Market‑wide credit or liquidity stress** – adverse implications for the value of liquid assets a bank holds, a widespread fall in market value or credit rating of unencumbered liquid assets, and constraints on raising intraday liquidity from the market or from correspondent banks. [1]

GRADE: ____ (correct / partial / wrong)

---

## q009 (numeric)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0236_00']`
- **question**: What RSF factor applies to cash, securities or other assets posted as initial margin for derivative contracts?
- **reference_answer**: An 85 per cent RSF factor applies to cash, securities or other assets posted as initial margin for derivative contracts (and to assets provided to contribute to a CCP's default fund) (cl. 236(1)); where assets posted as initial margin would otherwise receive a higher RSF factor, the higher factor applies (cl. 236(2)).
- **model_answer**:

The RSF factor that applies to cash, securities or other assets posted as initial margin for derivative contracts is **85 %** [1].

GRADE: ____ (correct / partial / wrong)

---

## q011 (definitional)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0004_01']`
- **question**: What does the document mean by an asset being “unencumbered”?
- **reference_answer**: 'Unencumbered' means free of legal, regulatory, contractual, or other restrictions on the ability of the bank to liquidate, sell, transfer or assign an asset (cl. 4(15)).
- **model_answer**:

An asset is considered **unencumbered** when it is free of any legal, regulatory, contractual, or other restrictions that would limit the bank’s ability to liquidate, sell, transfer, or assign that asset. [1]

GRADE: ____ (correct / partial / wrong)

---

## q012 (definitional)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0091_00']`
- **question**: Which obligations are described as “time-specific obligations”?
- **reference_answer**: Obligations which must be settled at a specific time within the day or have an expected intraday settlement deadline (cl. 4(14)).
- **model_answer**:

Time‑specific obligations are those that must be settled at a specific intraday deadline or that are critical to a bank’s business or reputation. They may include:  

* obligations with a time‑specific intraday deadline,  
* obligations required to settle positions in other payment and settlement systems,  
* obligations related to market activities, and  
* other critical obligations such as those in ancillary systems, Continuous Linked Settlement (CLS) pay‑ins, or return of overnight loans.  

[3]

GRADE: ____ (correct / partial / wrong)

---

## q013 (exact_term)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0281_00']`
- **question**: What are the five parts of the Liquidity Return that a bank is required to report?
- **reference_answer**: The SLS-based Liquidity Return has five parts: (1) domestic currency for Indian operations, (2) foreign currency for Indian operations, (3) combined Indian operations, (4) overseas branch operations, and (5) consolidated bank operations (cl. 35, cl. 282).
- **model_answer**:

The Liquidity Return that a bank must report is divided into five parts:

1. Domestic currency for Indian operations  
2. Foreign currency for Indian operations  
3. Combined Indian operations (domestic + foreign)  
4. Overseas branch operations  
5. Consolidated bank operations  

[1]

GRADE: ____ (correct / partial / wrong)

---

## q014 (exact_term)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0194_00', 'test_file_cl0199_00', 'test_file_annex_p0133_00']`
- **question**: What does the metric for “Available Unencumbered Assets” capture about a bank’s assets?
- **reference_answer**: It captures the quantity and key characteristics of a bank's available unencumbered assets, which have the potential to be used as collateral to raise additional secured funding in secondary markets and/or are eligible at central banks (cl. 198).
- **model_answer**:

The “Available Unencumbered Assets” metric captures the **quantity and key characteristics of a bank’s assets that are not pledged or otherwise restricted** and can be used as collateral for secured borrowing in secondary markets or for borrowing from the RBI/central banks. Specifically, it records the amount, type, location, estimated haircut required by the secondary market, and the expected monetised value of those assets. [1] [2] [3]

GRADE: ____ (correct / partial / wrong)

---

## q018 (numeric)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0242_00', 'test_file_cl0233_00']`
- **question**: Which asset categories receive a 50 per cent RSF factor under the NSFR framework?
- **reference_answer**: (1) Unencumbered Level 2B assets; (2) HQLA encumbered for between six months and less than one year; (3) loans to financial institutions and central banks with residual maturity of six months to less than one year; (4) deposits held at other financial institutions for operational purposes; (5) all other non-HQLA with residual maturity of less than one year, including loans to non-financial corporates, retail customers, SBCs, and sovereigns, PSEs and NDBs (cl. 234).
- **model_answer**:

The following asset categories are assigned a 50 % RSF factor under the NSFR framework:

1. **Unencumbered Level 2B assets** – assets that qualify as Level 2B under the LCR definition and are not encumbered. [2]  
2. **HQLA that are encumbered for 6 months to less than 1 year** – high‑quality liquid assets whose encumbrance period falls in this range. [2]  
3. **Loans to financial institutions and central banks with residual maturity of 6 months to less than 1 year** – such loans are treated at 50 % RSF. [2]  
4. **Deposits held at other financial institutions for operational purposes** – these deposits receive a 50 % RSF factor. [2]  
5. **All other non‑HQLA assets with residual maturity less than 1 year** – this includes loans to non‑financial corporate clients, loans to retail customers, SBCs, and loans to sovereigns, PSEs and NDBs (EXIM Bank, NABARD, NaBFID, NHB, and SIDBI). [2]  
6. **Any asset that is encumbered for 6 months to less than 1 year and would, if unencumbered, receive an RSF factor of 50 % or less** – such encumbered assets are assigned a 50 % RSF factor. [1]

GRADE: ____ (correct / partial / wrong)

---

## q019 (numeric)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0053_00']`
- **question**: What is the general inter-bank liability limit as a percentage of Net Worth, and under what CRAR condition may a bank maintain the higher limit?
- **reference_answer**: IBL must not exceed 200 per cent of Net Worth as on March 31 of the previous year (cl. 53(1)(i)). A bank whose CRAR is at least 25 per cent more than the minimum CRAR of 9 per cent, i.e. 11.25 per cent as on March 31 of the previous year, may maintain a higher IBL of up to 300 per cent of Net Worth (cl. 53(1)(ii)).
- **model_answer**:

The general inter‑bank liability (IBL) limit is **200 % of a bank’s Net Worth** as of March 31 of the previous year. A bank may maintain a higher limit of **up to 300 % of its Net Worth** if its Capital to Risk‑Weighted Assets Ratio (CRAR) is at least 25 % above the minimum CRAR of 9 %—i.e., a CRAR of **11.25 % or more** as of March 31 of the previous year. [1]

GRADE: ____ (correct / partial / wrong)

---

## q020 (definitional)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0004_00']`
- **question**: How does the document define a “Business Day” in relation to payment systems and correspondent banking services?
- **reference_answer**: 'Business Day' means the opening hours of the Large Value Payment System (LVPS) or of correspondent banking services during which a bank can receive and make payments in a local jurisdiction (cl. 4(1)).
- **model_answer**:

A “Business Day” is defined as the opening hours of the Large Value Payment System (LVPS) or of correspondent banking services during which a bank can receive and make payments in a local jurisdiction. [1]

GRADE: ____ (correct / partial / wrong)

---

## q021 (definitional)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0004_00']`
- **question**: What risk arises when a bank cannot efficiently meet its expected or unexpected cash flows and collateral needs without affecting its operations or financial condition?
- **reference_answer**: Funding Liquidity Risk: the risk that a bank will not be able to meet efficiently the expected and unexpected current and future cash flows and collateral needs without affecting either its daily operations or its financial condition (cl. 4(8)).
- **model_answer**:

The risk is **Funding Liquidity Risk** – the risk that a bank will not be able to meet efficiently the expected and unexpected current and future cash flows and collateral needs without affecting either its daily operations or its financial condition. [1]

GRADE: ____ (correct / partial / wrong)

---

## q022 (definitional)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0004_01']`
- **question**: What is meant by “Market Liquidity Risk” when a bank attempts to offset or eliminate a position at the prevailing market price?
- **reference_answer**: Market Liquidity Risk is the risk that a bank cannot easily offset or eliminate a position at the prevailing market price because of inadequate market depth or market disruption (cl. 4(10)).
- **model_answer**:

Market Liquidity Risk means the risk that a bank cannot easily offset or eliminate a position at the prevailing market price because of inadequate market depth or market disruption. [1]

GRADE: ____ (correct / partial / wrong)

---

## q023 (annex_table)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_annex_p0163_00']`
- **question**: According to the cash-flow slotting guidance, what benchmark proportions of Savings Bank and Current Account deposits may be treated as volatile, and which time buckets may be used for this volatile portion?
- **reference_answer**: Savings Bank deposits (10 per cent) and Current deposits (15 per cent) are generally withdrawable on demand and may be treated as volatile. The volatile portion can be placed in the Day 1, 2-7 days and 8-14 days buckets, depending on the bank's experience and estimates; the core portion may be placed in the over 1-3 years bucket. This is only a benchmark (Annex-V).
- **model_answer**:

Savings Bank deposits: 10 % may be treated as volatile, and Current (demand) deposits: 15 % may be treated as volatile.  
The volatile portion can be slot‑ed into the Day 1, 2‑7‑day, and 8‑14‑day time buckets. [1] [1]

GRADE: ____ (correct / partial / wrong)

---

## q025 (annex_table)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_annex_p0137_00', 'test_file_cl0089_00']`
- **question**: In the intraday liquidity monitoring return, which values and dates are reported for daily maximum intraday liquidity usage and available liquidity at the start of the business day?
- **reference_answer**: BLR-6 reports, for daily maximum intraday liquidity usage, the largest positive and largest negative net cumulative positions with their dates (maximum, 2nd maximum, 3rd maximum and average during the month). For available intraday liquidity at the start of the business day it reports the total value (minimum, 2nd minimum, 3rd minimum and average during the month), the dates, and the constituents (central bank reserves, collateral at the central bank and at ancillary systems, unencumbered liquid assets, credit lines, balances with other banks, others) (Annex-II, BLR-6).
- **model_answer**:

**Daily maximum intraday liquidity usage**  
The return requires the bank to report:  
- The maximum, 2nd maximum, and 3rd maximum daily intraday liquidity usage for the month;  
- The average daily intraday liquidity usage for the month;  
- The largest positive net cumulative position and the dates on which that position occurred;  
- The largest negative net cumulative position and the dates on which that position occurred.  
[1] [2]

**Available intraday liquidity at the start of the business day**  
The return requires the bank to report:  
- The minimum, 2nd minimum, and 3rd minimum available intraday liquidity at the start of each business day for the month;  
- The average available intraday liquidity at the start of each business day for the month;  
- The total value of available intraday liquidity at the start of the day and the dates on which that value occurred;  
- The constituents of that liquidity (central‑bank reserves, collateral pledged at the central bank, collateral pledged at ancillary systems, unencumbered liquid assets, total credit lines available, balances with other banks, and other items).  
[1] [2]

GRADE: ____ (correct / partial / wrong)

---

## q026 (annex_table)
- **gold_chunk_in_top5**: `False`
- **cited_chunk_ids**: `['test_file_cl0255_00', 'test_file_cl0265_00', 'test_file_annex_p0145_00']`
- **question**: Which totals and gap measures are shown in the Interest Rate Sensitivity Statement after the bank has classified its rate-sensitive assets and liabilities into time buckets?
- **reference_answer**: The Traditional Gap Analysis statement shows Total RSL (liabilities plus off-balance-sheet positions) and Total RSA (assets plus off-balance-sheet positions), followed by the Net Gap (Total RSA minus Total RSL), the Cumulative Gap, and the Net Gap as a percentage of Total Assets for each time bucket (Annex-III).
- **model_answer**:

The Interest Rate Sensitivity Statement, once the bank has bucketed its rate‑sensitive assets and liabilities, displays:

* **Total rate‑sensitive liabilities (RSL)** – the sum of the amounts in columns 3 to 12 of the table.  
* **Overall total** – the sum of columns 13 and 14 (the net position after adding assets and liabilities).  

These totals are used to compute the **Traditional Gap Analysis (TGA)** and the **Modified Duration Gap (MDG)**, the two gap measures required for the earnings‑ and economic‑value perspectives.  

[5] [3] [4]

GRADE: ____ (correct / partial / wrong)

---

## q028 (multi_clause)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0076_00']`
- **question**: When managing liquidity across overseas branches and subsidiaries, what requirements apply to liquidity at solo and consolidated levels, the transfer of liquidity within a group, and the ability of entities to withstand stress?
- **reference_answer**: A bank must maintain adequate liquidity at both solo and consolidated levels and actively monitor and control liquidity risk at the level of individual legal entities, foreign branches, subsidiaries and the Group, aggregating data and identifying constraints on the transfer of liquidity within the group (cl. 76(1)). Overseas branches and subsidiaries must follow the more stringent of host or home requirements, be self-sufficient, and withstand a range of severe but plausible stress scenarios on their own (paras 66 to 68); in extreme stress, branches abroad can rely on Head Office support but subsidiaries must be self-reliant (cl. 76(3)).
- **model_answer**:

- Liquidity must be maintained at both the solo and consolidated levels. [1]  
- Banks must actively monitor and control liquidity risks at the level of individual legal entities, foreign branches and subsidiaries, and the Group as a whole, aggregating data to develop a group‑wide view and identify constraints on intra‑group liquidity transfer. [1]  
- If a legal entity is subject to a regulatory regime other than RBI oversight, that regime prevails; otherwise the bank must follow bank‑like regulatory liquidity standards, and on a consolidated basis must adhere to the regulatory standards applicable to the Group. [1]  
- Overseas branches and subsidiaries must manage liquidity in accordance with the host or home country requirements, whichever is more stringent. [1]  
- They are expected to be self‑sufficient and able to withstand a range of severe but plausible stress‑test scenarios within the stress‑testing framework. [1]  
- In extreme stress, Indian banks’ branches abroad may rely on head‑office support, but subsidiaries must remain self‑reliant. [1]  
- A foreign bank operating in India must also be self‑reliant, though it may rely on parent support in extreme stress, taking into account constraints such as transferability and time lag of funds. [1]

GRADE: ____ (correct / partial / wrong)

---

## q029 (multi_clause)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0068_00', 'test_file_annex_p0159_00', 'test_file_cl0065_00']`
- **question**: How should a bank combine its stress-testing process with its contingency planning to identify liquidity vulnerabilities and respond to adverse outcomes?
- **reference_answer**: Stress test outcomes must be used to identify and quantify sources of potential liquidity strain, are discussed by the ALCO with remedial actions identified, and should play a key role in shaping contingent funding planning and the strategy to deal with liquidity stress; vulnerabilities are reported to the Board with an immediate plan of action (cl. 68). The CFP's design, plans and procedures must be closely integrated with ongoing liquidity risk analysis and with the scenarios and assumptions used in stress tests (cl. 71).
- **model_answer**:

A bank should integrate its stress‑testing process with its contingency planning in the following way:

1. **Use stress‑test outcomes to identify and quantify liquidity vulnerabilities** – The bank must analyse the results of liquidity stress tests to pinpoint potential strain, assess impacts on cash flows, liquidity position, profitability and solvency, and discuss these findings thoroughly with the Asset‑Liability Committee (ALCO).  
   [1]  

2. **Translate identified vulnerabilities into remedial actions** – Remedial or mitigating actions should be identified and taken to limit exposures, build a liquidity cushion and adjust the liquidity profile to fit the bank’s risk tolerance.  
   [1]  

3. **Incorporate stress‑test findings into the Contingency Funding Plan (CFP)** – The CFP must be formulated to respond to severe disruptions, covering a range of scenarios that include both bank‑specific and market‑wide stress. The plan should be commensurate with the bank’s complexity, risk profile and scope of operations.  
   [1] [2]  

4. **Detail contingency sources, escalation and lead times in the CFP** – The CFP should list available or potential contingency funding sources, the amount that can be drawn, clear escalation/prioritisation procedures, and the lead time required to tap each source.  
   [1] [2]  

5. **Regularly test and update the CFP** – The CFP must be regularly tested and updated to ensure it remains operationally robust, with clear lines of responsibility and escalation procedures.  
   [2]  

6. **Maintain documentation and reporting** – The bank must keep proper documentation of stress‑test results and the actions taken. If vulnerabilities are identified, they must be reported to the Board and a plan of action charted immediately; the Department of Supervision (DoS) should be informed if necessary.  
   [1]  

7. **Integrate stress testing into overall liquidity risk governance** – Stress testing should be part of the bank’s governance and management framework, serving as a forward‑looking risk assessment tool that alerts management to adverse outcomes and facilitates better planning.  
   [3]  

8. **Use stress‑test outcomes to adjust liquidity risk management strategies** – The results should be used to adjust liquidity risk management strategies, policies, and positions, and to develop effective contingency plans.  
   [2]  

By following these steps, a bank can combine its stress‑testing process with contingency planning to identify liquidity vulnerabilities and respond effectively to adverse outcomes.

GRADE: ____ (correct / partial / wrong)

---

## q030 (paraphrase)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0056_00', 'test_file_cl0060_00']`
- **question**: A bank has sufficient collateral on its balance sheet, but some of it is held at locations where it cannot be mobilised quickly. What should the bank consider when assessing whether this collateral can meet its borrowing and intraday needs?
- **reference_answer**: A bank must have sufficient collateral for expected and unexpected borrowing needs and margin increases, and consider the potential for disruptions that may require additional intraday collateral (cl. 59). It needs systems to calculate collateral positions in a timely manner and must be aware of the operational and timing requirements of accessing collateral given its physical location (cl. 60).
- **model_answer**:

The bank should evaluate the operational and timing constraints of accessing the collateral at those locations, monitor its collateral positions on an ongoing basis, and ensure that the collateral can be pledged or delivered quickly enough to meet its borrowing and intraday funding needs. It should also consider potential operational or liquidity disruptions that may require additional intraday collateral. [5] [1]

GRADE: ____ (correct / partial / wrong)

---

## q032 (paraphrase)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0088_01', 'test_file_cl0088_00']`
- **question**: A bank manages liquidity across multiple currencies, but currency swap markets become unavailable while several payment systems experience stress at the same time. What should the bank consider in its intraday liquidity assessment?
- **reference_answer**: A bank that manages intraday liquidity on a cross-currency basis shall consider the intraday liquidity implications of a closure of, or operational difficulties in, currency swap markets and of stresses occurring in multiple systems simultaneously (cl. 88(3)).
- **model_answer**:

The bank should assess the intraday liquidity implications of a closure of currency‑swap markets **and** the simultaneous stresses in multiple payment systems. In particular, it must evaluate how these events would affect:

* its daily maximum intraday liquidity usage,  
* the amount of intraday liquidity available at the start of the business day,  
* total payments, and  
* time‑specific obligations.  

In other words, the bank should consider the impact on its sources of available intraday liquidity at the start of the day and the broader intraday liquidity profile under these concurrent stresses.  

[1] [3]

GRADE: ____ (correct / partial / wrong)

---

## q033 (paraphrase)
- **gold_chunk_in_top5**: `True`
- **cited_chunk_ids**: `['test_file_cl0046_00', 'test_file_cl0015_00']`
- **question**: During a liquidity stress event, senior management needs more detailed and time-sensitive information than it receives under normal conditions. What capabilities should the bank’s liquidity MIS provide?
- **reference_answer**: The MIS must be reliable and provide timely, forward-looking information on the liquidity position of the bank and group to the Board and ALCO under normal and stress situations; cover all currencies and both branch/subsidiary and aggregate group basis; capture all sources of liquidity risk, including contingent risks and those from new activities; and be able to furnish more granular and time-sensitive information during stress events (cl. 49).
- **model_answer**:

During a liquidity stress event the bank’s liquidity MIS must be able to deliver **timely, forward‑looking, and granular information** that is more detailed than what is provided under normal conditions. Specifically, the MIS should:

* Provide **timely and forward‑looking information** on the liquidity position of the bank and the group to the Board and ALCO, both under normal and stress situations.  
* Cover **liquidity positions in all currencies** in which the bank conducts business, at both the subsidiary/branch level (across all countries where the bank is active) and at the aggregate group level.  
* Capture **all sources of liquidity risk**, including contingent risks and those arising from new activities.  
* Have the **ability to furnish more granular and time‑sensitive information** during stress events.  

These capabilities ensure that senior management receives the detailed, time‑critical data needed to manage liquidity risk effectively during a stress scenario.  

[1] [2]

GRADE: ____ (correct / partial / wrong)

---
