//+------------------------------------------------------------------+
//|                                       TrendFollowingEA.mq5       |
//|   MT5 client EA for Python AI trading server (ZeroMQ REQ/REP)   |
//|                                                                   |
//|   SETUP:                                                          |
//|   1. Download mql4-lib: https://github.com/dingmaotu/mql4-lib   |
//|   2. Copy Zmq/ folder to MQL5/Include/                          |
//|   3. Copy libzmq.dll to MQL5/Libraries/                         |
//|   4. Start Python server: python scripts/run_server.py          |
//|   5. Attach EA to XAUUSD M15 chart                              |
//|                                                                   |
//|   DESIGN:                                                         |
//|   - Detects M15 bar close via OnTick() timestamp change         |
//|   - Sends JSON bar data to Python server (ZMQ REQ)              |
//|   - Receives JSON trade command (ZMQ REP)                       |
//|   - Executes BUY/SELL/CLOSE/HOLD                                |
//|   - Trailing SL: mirrors Python Backtester logic exactly        |
//|   - All Print() strings ASCII only                              |
//+------------------------------------------------------------------+
#property copyright "TrendFollowingBot"
#property version   "1.00"
#property strict

#include <Zmq/Context.mqh>
#include <Zmq/Socket.mqh>
#include <Zmq/Message.mqh>

//--- Input parameters
input string InpServerAddr   = "tcp://127.0.0.1:5555"; // Python server address
input int    InpTimeoutMs    = 3000;                    // ZMQ recv timeout ms
input double InpSlAtrMult    = 1.5;                     // SL multiplier (info only; actual SL set by Python server)
input double InpMinLot       = 0.01;                    // Min lot size
input double InpMaxLot       = 1.0;                     // Max lot size
input bool   InpPaperMode    = false;                   // Log signals, skip orders
input int    InpMagicNumber  = 202600;                  // Magic number for orders

//--- ZeroMQ objects (global scope for lifetime management)
Context g_ctx("TrendFollowingEA");
Socket  g_req(g_ctx, ZMQ_REQ);
bool    g_connected = false;

//--- State
datetime g_last_bar_time = 0;  // timestamp of last processed M15 bar
double   g_position_sl   = 0;  // current SL price (updated by trailing logic)
ulong    g_ticket        = 0;  // current open position ticket (0 = no position)

//+------------------------------------------------------------------+
//| Expert initialization                                            |
//+------------------------------------------------------------------+
int OnInit()
{
   g_req.setLinger(0);
   g_req.setSendHighWaterMark(1);
   g_req.setReceiveHighWaterMark(1);
   g_req.setSendTimeout(InpTimeoutMs);
   g_req.setReceiveTimeout(InpTimeoutMs);

   if(!g_req.connect(InpServerAddr))
   {
      Print("ERROR: ZMQ connect failed to ", InpServerAddr);
      return(INIT_FAILED);
   }

   g_connected = true;
   PrintFormat("TrendFollowingEA: connected to %s", InpServerAddr);
   if(InpPaperMode)
      Print("PAPER MODE: signals logged, no real orders");
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Expert deinitialization                                          |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(g_connected)
   {
      g_req.disconnect(InpServerAddr);
      g_connected = false;
   }
   g_ctx.destroy();
   Print("TrendFollowingEA: deinitialized");
}

//+------------------------------------------------------------------+
//| Tick handler: detect M15 bar close                              |
//+------------------------------------------------------------------+
void OnTick()
{
   datetime bar0_time = iTime(_Symbol, PERIOD_M15, 0);
   if(bar0_time == g_last_bar_time)
      return;  // same M15 bar still forming
   g_last_bar_time = bar0_time;
   ProcessClosedBar();
}

//+------------------------------------------------------------------+
//| Process the just-closed M15 bar                                 |
//+------------------------------------------------------------------+
void ProcessClosedBar()
{
   // Closed bar is at index 1
   double bar_open   = iOpen (_Symbol, PERIOD_M15, 1);
   double bar_high   = iHigh (_Symbol, PERIOD_M15, 1);
   double bar_low    = iLow  (_Symbol, PERIOD_M15, 1);
   double bar_close  = iClose(_Symbol, PERIOD_M15, 1);
   long   bar_volume = iVolume(_Symbol, PERIOD_M15, 1);
   datetime bar_time = iTime(_Symbol, PERIOD_M15, 1);

   double spread_pts = (double)SymbolInfoInteger(_Symbol, SYMBOL_SPREAD);
   double atr        = ComputeATR14();
   int    hour_utc   = (int)TimeHour(TimeGMT());

   double account_balance = AccountInfoDouble(ACCOUNT_BALANCE);
   double account_equity  = AccountInfoDouble(ACCOUNT_EQUITY);

   // Refresh position state
   int    pos_count      = 0;
   int    pos_direction  = 0;
   double pos_open_price = 0.0;
   double pos_profit     = 0.0;
   string pos_open_time  = "";

   if(g_ticket != 0 && !PositionSelectByTicket(g_ticket))
      g_ticket = 0;

   if(g_ticket != 0)
   {
      pos_count     = 1;
      pos_direction = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
      pos_open_price = PositionGetDouble(POSITION_PRICE_OPEN);
      pos_profit     = PositionGetDouble(POSITION_PROFIT);
      // Recover SL from broker on EA restart (g_position_sl is 0 after reload)
      if(g_position_sl == 0.0)
         g_position_sl = PositionGetDouble(POSITION_SL);

      // Build ISO-like open time string
      datetime pos_open_dt = (datetime)PositionGetInteger(POSITION_TIME);
      MqlDateTime pdt;
      TimeToStruct(pos_open_dt, pdt);
      pos_open_time = StringFormat("%04d-%02d-%02dT%02d:%02d:%02d+00:00",
                                   pdt.year, pdt.mon, pdt.day,
                                   pdt.hour, pdt.min, pdt.sec);

      // Apply trailing stop (mirrors Python Backtester)
      if(atr > 0.0)
         UpdateTrailingStop(bar_close, atr);
   }

   // Build ISO bar timestamp
   MqlDateTime bdt;
   TimeToStruct(bar_time, bdt);
   string ts = StringFormat("%04d-%02d-%02dT%02d:%02d:%02d+00:00",
                            bdt.year, bdt.mon, bdt.day,
                            bdt.hour, bdt.min, bdt.sec);

   // Build JSON request string
   string req_json = StringFormat(
      "{\"timestamp\":\"%s\","
      "\"open\":%.5f,\"high\":%.5f,\"low\":%.5f,\"close\":%.5f,"
      "\"volume\":%d,\"spread_pts\":%.2f,\"atr\":%.5f,\"hour_utc\":%d,"
      "\"account_balance\":%.2f,\"account_equity\":%.2f,"
      "\"pos_count\":%d,\"pos_direction\":%d,"
      "\"pos_open_price\":%.5f,\"pos_open_time\":\"%s\","
      "\"pos_profit\":%.2f,\"is_news_blackout\":false}",
      ts,
      bar_open, bar_high, bar_low, bar_close,
      (int)bar_volume, spread_pts, atr, hour_utc,
      account_balance, account_equity,
      pos_count, pos_direction,
      pos_open_price, pos_open_time,
      pos_profit
   );

   // Send to Python server and receive reply
   string rep_json = SendRequest(req_json);
   if(rep_json == "")
   {
      Print("WARNING: no reply from server -- HOLD this bar");
      return;
   }

   // Parse reply fields
   string action = JsonExtractString(rep_json, "action");
   double lots   = JsonExtractDouble(rep_json, "lots");
   double sl_pts = JsonExtractDouble(rep_json, "sl_pts");
   string mode   = JsonExtractString(rep_json, "mode");
   string reason = JsonExtractString(rep_json, "reason");

   PrintFormat("BAR %s | action=%s lots=%.2f sl_pts=%.2f mode=%s reason=%s",
               ts, action, lots, sl_pts, mode, reason);

   if(InpPaperMode || mode == "PAPER")
   {
      Print("PAPER: signal logged, skipping order execution");
      return;
   }

   // Execute trade command
   if(action == "BUY" && g_ticket == 0)
      OpenPosition(ORDER_TYPE_BUY, lots, sl_pts);
   else if(action == "SELL" && g_ticket == 0)
      OpenPosition(ORDER_TYPE_SELL, lots, sl_pts);
   else if(action == "CLOSE" && g_ticket != 0)
      ClosePosition();
   // HOLD: do nothing
}

//+------------------------------------------------------------------+
//| Open a new position                                              |
//+------------------------------------------------------------------+
void OpenPosition(ENUM_ORDER_TYPE order_type, double lots, double sl_pts)
{
   // Clip and round lot to broker minimum step
   double lot_step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(lot_step <= 0) lot_step = 0.01;
   lots = MathFloor(lots / lot_step) * lot_step;
   lots = MathMax(InpMinLot, MathMin(InpMaxLot, lots));

   double ask    = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid    = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double price, sl;

   // sl_pts is already an ATR-based price distance in raw price units (e.g. 22.5 USD
   // for XAUUSD).  Do NOT multiply by _Point -- that would make the SL 100x too tight.
   if(order_type == ORDER_TYPE_BUY)
   {
      price = ask;
      sl    = price - sl_pts;
   }
   else
   {
      price = bid;
      sl    = price + sl_pts;
   }

   MqlTradeRequest req = {};
   MqlTradeResult  res = {};
   req.action    = TRADE_ACTION_DEAL;
   req.symbol    = _Symbol;
   req.volume    = lots;
   req.type      = order_type;
   req.price     = price;
   req.sl        = sl;
   req.tp        = 0.0;
   req.deviation = 5;
   req.magic     = InpMagicNumber;
   req.comment   = "TFBot";

   if(!OrderSend(req, res))
   {
      PrintFormat("ERROR: OrderSend failed retcode=%d", (int)res.retcode);
      return;
   }

   // Find the new position ticket by magic number (res.deal is deal ID, not position ticket)
   g_ticket = 0;
   for(int i = 0; i < PositionsTotal(); i++)
   {
      ulong pos_tick = PositionGetTicket(i);
      if(PositionSelectByTicket(pos_tick) &&
         PositionGetString(POSITION_SYMBOL) == _Symbol &&
         (int)PositionGetInteger(POSITION_MAGIC) == InpMagicNumber)
      {
         g_ticket = pos_tick;
         break;
      }
   }
   if(g_ticket == 0)
   {
      PrintFormat("WARNING: could not find position after OrderSend deal=%d", (int)res.deal);
      return;
   }
   g_position_sl = sl;
   PrintFormat("OPENED %s %.2f lots @ %.5f SL=%.5f ticket=%d",
               (order_type == ORDER_TYPE_BUY) ? "BUY" : "SELL",
               lots, price, sl, g_ticket);
}

//+------------------------------------------------------------------+
//| Close the open position at market                               |
//+------------------------------------------------------------------+
void ClosePosition()
{
   if(g_ticket == 0) return;
   if(!PositionSelectByTicket(g_ticket))
   {
      g_ticket = 0;
      return;
   }

   MqlTradeRequest req = {};
   MqlTradeResult  res = {};
   req.action    = TRADE_ACTION_DEAL;
   req.symbol    = _Symbol;
   req.volume    = PositionGetDouble(POSITION_VOLUME);
   req.type      = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY)
                   ? ORDER_TYPE_SELL : ORDER_TYPE_BUY;
   req.price     = (req.type == ORDER_TYPE_BUY)
                   ? SymbolInfoDouble(_Symbol, SYMBOL_ASK)
                   : SymbolInfoDouble(_Symbol, SYMBOL_BID);
   req.deviation = 5;
   req.magic     = InpMagicNumber;
   req.comment   = "TFBot_close";

   if(!OrderSend(req, res))
      PrintFormat("ERROR: ClosePosition failed retcode=%d", (int)res.retcode);
   else
   {
      PrintFormat("CLOSED position ticket=%d", g_ticket);
      g_ticket      = 0;
      g_position_sl = 0.0;
   }
}

//+------------------------------------------------------------------+
//| Trailing stop -- mirrors Python Backtester trailing logic       |
//|                                                                   |
//| Thresholds (same as Backtester and TradingEnv):                 |
//|   unrealized >= 3*ATR: trail SL = price - dir*1.5*ATR          |
//|   unrealized >= 2*ATR: trail SL = price - dir*1.0*ATR          |
//|   unrealized >= 1*ATR: move SL to breakeven (entry price)       |
//+------------------------------------------------------------------+
void UpdateTrailingStop(double close_price, double atr)
{
   if(g_ticket == 0) return;
   if(!PositionSelectByTicket(g_ticket)) { g_ticket = 0; return; }

   int    pos_dir = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
   double entry   = PositionGetDouble(POSITION_PRICE_OPEN);
   double unrealized = (close_price - entry) * pos_dir;

   double new_sl = g_position_sl;

   if(unrealized >= 3.0 * atr)
      new_sl = close_price - pos_dir * 1.5 * atr;
   else if(unrealized >= 2.0 * atr)
      new_sl = close_price - pos_dir * 1.0 * atr;
   else if(unrealized >= 1.0 * atr)
      new_sl = entry;

   // Only tighten stop (never widen it)
   bool should_update = (pos_dir == 1)
                        ? (new_sl > g_position_sl)
                        : (new_sl < g_position_sl);
   if(!should_update) return;

   MqlTradeRequest req = {};
   MqlTradeResult  res = {};
   req.action   = TRADE_ACTION_SLTP;
   req.symbol   = _Symbol;
   req.position = g_ticket;
   req.sl       = new_sl;
   req.tp       = PositionGetDouble(POSITION_TP);

   if(OrderSend(req, res))
   {
      g_position_sl = new_sl;
      PrintFormat("TRAILING SL updated: %.5f", new_sl);
   }
   else
      PrintFormat("WARNING: SLTP update failed retcode=%d", (int)res.retcode);
}

//+------------------------------------------------------------------+
//| Compute ATR(14) from last 15 closed M15 bars                   |
//+------------------------------------------------------------------+
double ComputeATR14()
{
   double h[], l[], c[];
   // Copy 15 bars starting from index 1 (closed bars only)
   if(CopyHigh (_Symbol, PERIOD_M15, 1, 15, h) < 15) return 0.0;
   if(CopyLow  (_Symbol, PERIOD_M15, 1, 15, l) < 15) return 0.0;
   if(CopyClose(_Symbol, PERIOD_M15, 1, 15, c) < 15) return 0.0;

   double sum_tr = 0.0;
   for(int i = 0; i < 14; i++)
   {
      // True Range = max(H-L, |H-Cprev|, |L-Cprev|)
      double tr = MathMax(h[i] - l[i],
                  MathMax(MathAbs(h[i] - c[i + 1]),
                          MathAbs(l[i] - c[i + 1])));
      sum_tr += tr;
   }
   return sum_tr / 14.0;
}

//+------------------------------------------------------------------+
//| Send ZMQ request, return reply string (empty string on error)  |
//+------------------------------------------------------------------+
string SendRequest(const string json_str)
{
   if(!g_connected) return "";

   ZmqMsg req_msg(json_str);
   if(!g_req.send(req_msg, false))
   {
      Print("ERROR: ZMQ send failed");
      return "";
   }

   ZmqMsg rep_msg;
   if(!g_req.recv(rep_msg, false))
   {
      Print("ERROR: ZMQ recv timeout -- server may be down");
      return "";
   }
   return rep_msg.getData();
}

//+------------------------------------------------------------------+
//| Extract string value from flat JSON (key:"value" format)       |
//+------------------------------------------------------------------+
string JsonExtractString(const string json, const string key)
{
   string search = "\"" + key + "\":\"";
   int pos = StringFind(json, search);
   if(pos < 0) return "";
   pos += StringLen(search);
   int end = StringFind(json, "\"", pos);
   if(end < 0) return "";
   return StringSubstr(json, pos, end - pos);
}

//+------------------------------------------------------------------+
//| Extract double value from flat JSON (key:number format)        |
//+------------------------------------------------------------------+
double JsonExtractDouble(const string json, const string key)
{
   string search = "\"" + key + "\":";
   int pos = StringFind(json, search);
   if(pos < 0) return 0.0;
   pos += StringLen(search);
   int end_comma = StringFind(json, ",", pos);
   int end_brace = StringFind(json, "}", pos);
   int end;
   if(end_comma < 0)      end = end_brace;
   else if(end_brace < 0) end = end_comma;
   else                   end = (int)MathMin(end_comma, end_brace);
   if(end < 0) return 0.0;
   return StringToDouble(StringSubstr(json, pos, end - pos));
}
//+------------------------------------------------------------------+
