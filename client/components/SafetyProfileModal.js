import React, { useEffect, useState } from 'react';
import {
  Modal,
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';

const PROFILE_KEY = '@mediscan_safety_profile';
const CONDITIONS = ['BP', 'Sugar', 'Pregnancy', 'Kidney'];

// Custom hook: local profile load, save aur delete handle karta hai
export function useSafetyProfile() {
  const [mode, setMode] = useState('general');
  const [profile, setProfile] = useState(null);
  const [modalVisible, setModalVisible] = useState(false);

  // App khulte hi saved profile read karo
  useEffect(() => {
    (async () => {
      try {
        const saved = await AsyncStorage.getItem(PROFILE_KEY);
        if (saved) setProfile(JSON.parse(saved));
      } catch {}
    })();
  }, []);

  const switchMode = (nextMode) => {
    if (nextMode === 'general') {
      setMode('general');
      return;
    }
    setMode('safety');
    if (!profile?.problem?.trim()) {
      setModalVisible(true);
    }
  };

  const saveProfile = async (newProfile) => {
    setProfile(newProfile);
    setModalVisible(false);
    setMode('safety');
    try {
      await AsyncStorage.setItem(PROFILE_KEY, JSON.stringify(newProfile));
    } catch {}
  };

  const clearProfile = async () => {
    setProfile(null);
    setMode('general');
    setModalVisible(false);
    try {
      await AsyncStorage.removeItem(PROFILE_KEY);
    } catch {}
  };

  const cancelModal = () => {
    setModalVisible(false);
    if (!profile?.problem?.trim()) {
      setMode('general');
    }
  };

  return {
    mode,
    profile,
    modalVisible,
    setModalVisible,
    switchMode,
    saveProfile,
    clearProfile,
    cancelModal,
  };
}

// Compact Safety Check popup form
export function SafetyProfileModal({
  visible,
  initialProfile,
  isDark,
  onSave,
  onCancel,
  onClear,
}) {
  const [problem, setProblem] = useState('');
  const [conditions, setConditions] = useState([]);
  const [currentMedsOrAllergy, setCurrentMedsOrAllergy] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    if (visible) {
      setProblem(initialProfile?.problem || '');
      setConditions(initialProfile?.conditions || []);
      setCurrentMedsOrAllergy(initialProfile?.currentMedsOrAllergy || '');
      setError('');
    }
  }, [visible, initialProfile]);

  const toggleChip = (item) => {
    setConditions((prev) =>
      prev.includes(item) ? prev.filter((c) => c !== item) : [...prev, item]
    );
  };

  const handleSave = () => {
    if (!problem.trim()) {
      setError('Problem likhna zaroori hai.');
      return;
    }
    onSave({
      problem: problem.trim(),
      conditions,
      currentMedsOrAllergy: currentMedsOrAllergy.trim(),
    });
  };

  const bg = isDark ? '#0F172A' : '#FFFFFF';
  const border = isDark ? '#334155' : '#E2E8F0';
  const textMain = isDark ? '#F8FAFC' : '#0F172A';
  const textSub = isDark ? '#94A3B8' : '#475569';

  return (
    <Modal visible={visible} animationType="fade" transparent onRequestClose={onCancel}>
      <View style={styles.overlay}>
        <View style={[styles.sheet, { backgroundColor: bg, borderColor: border }]}>
          <View style={styles.headerRow}>
            <Text style={[styles.heading, { color: textMain }]}>Safety Check</Text>
            {initialProfile?.problem ? (
              <Pressable onPress={onClear}>
                <Text style={styles.clearLink}>Clear</Text>
              </Pressable>
            ) : null}
          </View>

          <Text style={[styles.label, { color: textSub }]}>Problem *</Text>
          <TextInput
            value={problem}
            onChangeText={(t) => {
              setProblem(t);
              if (error) setError('');
            }}
            placeholder="e.g. Bukhar, sir dard, gas"
            placeholderTextColor={textSub}
            style={[styles.input, { borderColor: error ? '#DC2626' : border, color: textMain }]}
          />
          {error ? <Text style={styles.errText}>{error}</Text> : null}

          <Text style={[styles.label, { color: textSub }]}>Condition (optional)</Text>
          <View style={styles.chipRow}>
            {CONDITIONS.map((item) => {
              const active = conditions.includes(item);
              return (
                <Pressable
                  key={item}
                  onPress={() => toggleChip(item)}
                  style={[
                    styles.chip,
                    {
                      borderColor: active ? '#0F766E' : border,
                      backgroundColor: active ? '#0F766E' : 'transparent',
                    },
                  ]}
                >
                  <Text style={{ color: active ? '#FFFFFF' : textMain, fontSize: 12.5, fontWeight: '500' }}>
                    {item}
                  </Text>
                </Pressable>
              );
            })}
          </View>

          <Text style={[styles.label, { color: textSub }]}>
            Allergy / Current dawai (optional)
          </Text>
          <TextInput
            value={currentMedsOrAllergy}
            onChangeText={setCurrentMedsOrAllergy}
            placeholder="e.g. Penicillin, Dolo 650"
            placeholderTextColor={textSub}
            style={[styles.input, { borderColor: border, color: textMain }]}
          />

          <View style={styles.btnRow}>
            <Pressable onPress={onCancel} style={[styles.btnOutline, { borderColor: border }]}>
              <Text style={{ color: textSub, fontWeight: '600' }}>Cancel</Text>
            </Pressable>
            <Pressable onPress={handleSave} style={styles.btnPrimary}>
              <Text style={{ color: '#FFFFFF', fontWeight: '600' }}>Save</Text>
            </Pressable>
          </View>
        </View>
      </View>
    </Modal>
  );
}

// Toggle ke neeche patli active strip
export function ActiveProfileBar({ profile, isDark, onEdit }) {
  if (!profile?.problem) return null;
  const bg = isDark ? '#134E4A' : '#CCFBF1';
  const textMain = isDark ? '#F0FDFA' : '#115E59';

  return (
    <View style={[styles.bar, { backgroundColor: bg }]}>
      <Text style={[styles.barText, { color: textMain }]} numberOfLines={1}>
        Checking: <Text style={{ fontWeight: '700' }}>{profile.problem}</Text>
        {profile.conditions?.length ? ` • ${profile.conditions.join(', ')}` : ''}
      </Text>
      <Pressable onPress={onEdit} style={styles.editBtn}>
        <Text style={{ color: '#0F766E', fontWeight: '700', fontSize: 12 }}>Edit</Text>
      </Pressable>
    </View>
  );
}

const styles = StyleSheet.create({
  overlay: {
    flex: 1,
    backgroundColor: 'rgba(15,23,42,0.55)',
    justifyContent: 'center',
    padding: 20,
  },
  sheet: {
    borderRadius: 14,
    borderWidth: 1,
    padding: 16,
  },
  headerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 8,
  },
  heading: { fontSize: 17, fontWeight: '700' },
  clearLink: { color: '#DC2626', fontSize: 13, fontWeight: '600' },
  label: { fontSize: 12.5, fontWeight: '600', marginTop: 10, marginBottom: 5 },
  input: {
    borderWidth: 1,
    borderRadius: 9,
    paddingHorizontal: 11,
    paddingVertical: 9,
    fontSize: 14,
  },
  errText: { color: '#DC2626', fontSize: 12, marginTop: 4 },
  chipRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 7 },
  chip: {
    borderWidth: 1,
    borderRadius: 18,
    paddingHorizontal: 11,
    paddingVertical: 6,
  },
  btnRow: { flexDirection: 'row', gap: 10, marginTop: 16 },
  btnOutline: {
    flex: 1,
    borderWidth: 1,
    borderRadius: 9,
    paddingVertical: 10,
    alignItems: 'center',
  },
  btnPrimary: {
    flex: 1.3,
    backgroundColor: '#0F766E',
    borderRadius: 9,
    paddingVertical: 10,
    alignItems: 'center',
  },
  bar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 10,
    paddingVertical: 8,
    borderRadius: 9,
    marginBottom: 10,
    gap: 8,
  },
  barText: { flex: 1, fontSize: 12.5 },
  editBtn: {
    backgroundColor: '#FFFFFF',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 6,
  },
});