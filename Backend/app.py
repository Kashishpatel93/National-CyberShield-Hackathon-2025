# app.py (with enhanced error handling)
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from datetime import datetime
import json
import math
import traceback

app = Flask(__name__)
CORS(app)

# High-risk countries list
HIGH_RISK_COUNTRIES = ['Panama', 'Cayman Islands', 'Malta', 'Cyprus', 
                       'Mauritius', 'Bahamas', 'Seychelles', 'British Virgin Islands']

# Suspicious institution keywords
SUSPICIOUS_KEYWORDS = ['shell', 'offshore', 'trust', 'holding', 'corp', 'llc', 'group', 'investments', 'capital', 'fund']

def normalize_transaction(transaction):
    """Normalize transaction data and handle missing values"""
    normalized = {}
    
    # Handle each field with proper defaults
    normalized['id'] = transaction.get('id', 'unknown')
    normalized['from_id'] = transaction.get('from_id', 'unknown')
    normalized['to_id'] = transaction.get('to_id', 'unknown')
    
    # Handle amount - convert to float with default 0
    try:
        normalized['amount'] = float(transaction.get('amount', 0))
    except (ValueError, TypeError):
        normalized['amount'] = 0
    
    # Handle countries
    normalized['from_country'] = transaction.get('from_country', 'unknown')
    normalized['to_country'] = transaction.get('to_country', 'unknown')
    
    # Handle timestamp
    normalized['timestamp'] = transaction.get('timestamp', '')
    
    # Handle optional fields
    normalized['institution_type'] = transaction.get('institution_type', '')
    
    return normalized

def rule_based_detection(transaction):
    """Rule-based detection"""
    risk_level = 'low'
    explanations = []
    
    # Amount-based rules
    amount = float(transaction.get('amount', 0))
    if amount > 50000:
        risk_level = 'high'
        explanations.append('Very high value transaction (>$50,000)')
    elif amount > 10000:
        if risk_level != 'high':
            risk_level = 'medium'
        explanations.append('High value transaction (>$10,000)')
    
    # Country-based rules
    if transaction.get('from_country') in HIGH_RISK_COUNTRIES:
        risk_level = 'high'
        explanations.append(f'High-risk source country: {transaction.get("from_country")}')
    if transaction.get('to_country') in HIGH_RISK_COUNTRIES:
        risk_level = 'high'
        explanations.append(f'High-risk destination country: {transaction.get("to_country")}')
    
    # Institution-based rules
    institution = str(transaction.get('institution_type', '')).lower()
    if any(keyword in institution for keyword in SUSPICIOUS_KEYWORDS):
        if risk_level != 'high':
            risk_level = 'medium'
        explanations.append('Suspicious institution type')
    
    # Round amount checking (structured transactions)
    if amount % 1000 == 0 and amount > 5000:
        explanations.append('Round amount transaction (possible structuring)')
        if risk_level == 'low':
            risk_level = 'medium'
    
    # Night time transactions (if timestamp available)
    if 'timestamp' in transaction and transaction['timestamp']:
        try:
            tx_time = datetime.strptime(transaction['timestamp'], '%Y-%m-%d %H:%M:%S')
            if tx_time.hour < 6 or tx_time.hour > 22:  # Unusual hours
                explanations.append('Unusual transaction time (outside normal business hours)')
                if risk_level == 'low':
                    risk_level = 'medium'
        except:
            pass
    
    return risk_level, explanations

def detect_with_gnn(transactions, current_tx):
    """Simulate GNN-like behavior using network analysis"""
    # Simple simulation of network analysis
    from_entity = current_tx.get('from_id', '')
    to_entity = current_tx.get('to_id', '')
    
    # Count transactions with same entities
    from_count = sum(1 for tx in transactions if tx.get('from_id') == from_entity)
    to_count = sum(1 for tx in transactions if tx.get('to_id') == to_entity)
    
    risk_level = 'low'
    explanations = []
    
    if from_count > 10:
        risk_level = 'medium'
        explanations.append(f'High transaction volume from entity: {from_count} transactions')
    
    if to_count > 8:
        risk_level = 'high' if risk_level != 'high' else risk_level
        explanations.append(f'High transaction volume to entity: {to_count} transactions')
    
    # Check for circular transactions
    circular_count = 0
    for tx in transactions:
        if (tx.get('from_id') == to_entity and tx.get('to_id') == from_entity):
            circular_count += 1
    
    if circular_count > 0:
        risk_level = 'high' if risk_level != 'high' else 'medium'
        explanations.append(f'Circular transaction detected: {circular_count} instances')
    
    return risk_level, explanations

def detect_with_lstm(transactions, current_tx):
    """Simulate LSTM-like behavior using sequence analysis"""
    entity_id = current_tx.get('from_id', '')
    entity_txs = [tx for tx in transactions if tx.get('from_id') == entity_id or tx.get('to_id') == entity_id]
    
    risk_level = 'low'
    explanations = []
    
    if len(entity_txs) > 5:
        # Check for rapid succession transactions
        if 'timestamp' in current_tx and current_tx['timestamp'] and len(entity_txs) > 1:
            try:
                current_time = datetime.strptime(current_tx['timestamp'], '%Y-%m-%d %H:%M:%S')
                recent_txs = [tx for tx in entity_txs if tx != current_tx and 'timestamp' in tx and tx['timestamp']]
                
                if recent_txs:
                    last_tx_time = datetime.strptime(recent_txs[-1]['timestamp'], '%Y-%m-%d %H:%M:%S')
                    time_diff = (current_time - last_tx_time).total_seconds() / 3600  # hours
                    
                    if time_diff < 1:  # Less than 1 hour between transactions
                        risk_level = 'medium'
                        explanations.append('Rapid succession transactions detected')
            except:
                pass
        
        # Check for structuring (multiple transactions just below reporting threshold)
        amounts = []
        for tx in entity_txs:
            try:
                amounts.append(float(tx.get('amount', 0)))
            except (ValueError, TypeError):
                amounts.append(0)
                
        structuring_count = sum(1 for amt in amounts if 9000 <= amt <= 10000)
        
        if structuring_count >= 3:
            risk_level = 'high' if risk_level != 'high' else risk_level
            explanations.append(f'Possible structuring: {structuring_count} transactions just below $10,000')
    
    return risk_level, explanations

def detect_with_autoencoder(transactions, current_tx):
    """Simulate Autoencoder-like behavior using statistical analysis"""
    risk_level = 'low'
    explanations = []
    
    # Get all transaction amounts
    amounts = []
    for tx in transactions:
        try:
            amounts.append(float(tx.get('amount', 0)))
        except (ValueError, TypeError):
            amounts.append(0)
    
    if len(amounts) > 5:  # Need enough data for statistical analysis
        try:
            current_amount = float(current_tx.get('amount', 0))
            mean_amount = np.mean(amounts)
            std_amount = np.std(amounts)
            
            # If standard deviation is 0, set it to a small value to avoid division by zero
            if std_amount == 0:
                std_amount = 1
            
            # Calculate z-score
            z_score = abs((current_amount - mean_amount) / std_amount)
            
            # Flag transactions that are statistical outliers
            if z_score > 2.5:  # More than 2.5 standard deviations from mean
                risk_level = 'high'
                explanations.append(f'Statistical outlier: {z_score:.2f} standard deviations from mean')
            elif z_score > 1.5:
                risk_level = 'medium' if risk_level != 'high' else risk_level
                explanations.append(f'Moderate statistical outlier: {z_score:.2f} standard deviations from mean')
        except:
            pass
    
    return risk_level, explanations

@app.route('/api/analyze', methods=['POST'])
def analyze_transactions():
    try:
        data = request.json
        print(f"Received data with {len(data['transactions'])} transactions")
        
        transactions = data['transactions']
        use_gnn = data['models']['gnn']
        use_lstm = data['models']['lstm']
        use_autoencoder = data['models']['autoencoder']
        use_xai = data['models']['xai']
        
        # Normalize all transactions
        normalized_transactions = [normalize_transaction(tx) for tx in transactions]
        
        results = []
        
        # Process each transaction
        for i, transaction in enumerate(normalized_transactions):
            risk_scores = {'low': 0, 'medium': 0, 'high': 0}
            explanations = []
            models_used = []
            
            # Apply selected models
            if use_gnn:
                try:
                    gnn_risk, gnn_explanations = detect_with_gnn(normalized_transactions, transaction)
                    risk_scores[gnn_risk] += 1
                    explanations.extend(gnn_explanations)
                    models_used.append('GNN')
                except Exception as e:
                    print(f"GNN error for transaction {i}: {e}")
            
            if use_lstm:
                try:
                    lstm_risk, lstm_explanations = detect_with_lstm(normalized_transactions, transaction)
                    risk_scores[lstm_risk] += 1
                    explanations.extend(lstm_explanations)
                    models_used.append('LSTM')
                except Exception as e:
                    print(f"LSTM error for transaction {i}: {e}")
            
            if use_autoencoder:
                try:
                    ae_risk, ae_explanations = detect_with_autoencoder(normalized_transactions, transaction)
                    risk_scores[ae_risk] += 1
                    explanations.extend(ae_explanations)
                    models_used.append('Autoencoder')
                except Exception as e:
                    print(f"Autoencoder error for transaction {i}: {e}")
            
            # Always apply rule-based detection
            try:
                rule_risk, rule_explanations = rule_based_detection(transaction)
                risk_scores[rule_risk] += 1
                explanations.extend(rule_explanations)
                models_used.append('Rules')
            except Exception as e:
                print(f"Rule-based detection error for transaction {i}: {e}")
            
            # Determine final risk level
            if risk_scores['high'] >= 1:
                final_risk = 'high'
            elif risk_scores['medium'] >= 1:
                final_risk = 'medium'
            else:
                final_risk = 'low'
            
            # Remove duplicate explanations
            explanations = list(set(explanations))
            
            results.append({
                'id': transaction.get('id', f'tx_{i}'),
                'from_id': transaction.get('from_id', 'unknown'),
                'to_id': transaction.get('to_id', 'unknown'),
                'amount': transaction.get('amount', 0),
                'from_country': transaction.get('from_country', 'unknown'),
                'to_country': transaction.get('to_country', 'unknown'),
                'riskLevel': final_risk,
                'explanation': '; '.join(explanations) if explanations else 'No issues detected',
                'modelUsed': ', '.join(set(models_used))
            })
        
        return jsonify({'results': results})
    
    except Exception as e:
        print(f"API error: {e}")
        print(traceback.format_exc())
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500

        
@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'Money Laundering Detection API is running'})

@app.route('/api/debug', methods=['POST'])
def debug_transactions():
    """Debug endpoint to see what data is being received"""
    try:
        data = request.json
        print("Debug - received data:")
        print(f"Number of transactions: {len(data['transactions'])}")
        
        if data['transactions']:
            print("First transaction sample:")
            print(data['transactions'][0])
            
            print("All columns in first transaction:")
            print(list(data['transactions'][0].keys()))
        
        return jsonify({
            'transaction_count': len(data['transactions']),
            'sample_transaction': data['transactions'][0] if data['transactions'] else {},
            'all_columns': list(data['transactions'][0].keys()) if data['transactions'] else []
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Money Laundering Detection API...")
    print("Available at: http://localhost:5000")
    print("Health check: http://localhost:5000/api/health")
    app.run(debug=True, port=5000)