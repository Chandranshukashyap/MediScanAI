import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

const VERDICT_COLORS = {
  green: {
    accent: '#15803D',
    lightBg: '#DCFCE7',
    darkBg: '#052E16',
    tag: 'GREEN • MATCH',
  },
  yellow: {
    accent: '#B45309',
    lightBg: '#FEF3C7',
    darkBg: '#451A03',
    tag: 'YELLOW • CAUTION',
  },
  red: {
    accent: '#B91C1C',
    lightBg: '#FEE2E2',
    darkBg: '#450A0A',
    tag: 'RED • MISMATCH / AVOID',
  },
};

export function SafetyVerdictCard({ safetyMatch, isDark }) {
  if (!safetyMatch) return null;
  const c = VERDICT_COLORS[safetyMatch.color] || VERDICT_COLORS.yellow;

  return (
    <View
      style={[
        styles.verdictCard,
        {
          backgroundColor: isDark ? c.darkBg : c.lightBg,
          borderColor: c.accent,
        },
      ]}
    >
      <Text style={[styles.tag, { color: c.accent }]}>{c.tag}</Text>
      <Text style={[styles.headline, { color: isDark ? '#F8FAFC' : '#0F172A' }]}>
        {safetyMatch.headline}
      </Text>
      <Text style={[styles.body, { color: isDark ? '#CBD5E1' : '#334155' }]}>
        {safetyMatch.reason}
      </Text>

      {safetyMatch.composition_warning ? (
        <View style={[styles.saltBox, { borderColor: c.accent }]}>
          <Text style={{ color: c.accent, fontWeight: '700', fontSize: 12.5 }}>
            Duplicate Salt Alert: {safetyMatch.composition_warning}
          </Text>
        </View>
      ) : null}
    </View>
  );
}

export function FinalWarningCard({ warning, color, isDark }) {
  if (!warning) return null;
  const isRed = color === 'red';
  const accent = isRed ? '#B91C1C' : '#B45309';
  const bg = isDark
    ? isRed
      ? '#450A0A'
      : '#451A03'
    : isRed
      ? '#FEF2F2'
      : '#FFFBEB';

  return (
    <View style={[styles.warningBox, { backgroundColor: bg, borderColor: accent }]}>
      <Text style={[styles.warningTitle, { color: accent }]}>
        {isRed ? 'Zaroori Warning' : 'Dhyaan Rakhein'}
      </Text>
      <Text style={[styles.warningText, { color: isDark ? '#F8FAFC' : '#1E293B' }]}>
        {warning}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  verdictCard: {
    borderWidth: 1,
    borderLeftWidth: 5,
    borderRadius: 12,
    padding: 14,
    marginBottom: 12,
  },
  tag: {
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.6,
    marginBottom: 4,
  },
  headline: {
    fontSize: 17,
    fontWeight: '700',
    marginBottom: 5,
  },
  body: {
    fontSize: 14,
    lineHeight: 20,
  },
  saltBox: {
    marginTop: 10,
    borderWidth: 1,
    borderRadius: 8,
    padding: 8,
  },
  warningBox: {
    borderWidth: 1,
    borderRadius: 12,
    padding: 14,
    marginTop: 12,
    marginBottom: 8,
  },
  warningTitle: {
    fontSize: 14,
    fontWeight: '700',
    marginBottom: 4,
  },
  warningText: {
    fontSize: 13.5,
    lineHeight: 19,
  },
});