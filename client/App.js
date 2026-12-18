import React, { useState, useEffect } from 'react';
import {
  SafeAreaView,
  View,
  Text,
  TextInput,
  TouchableOpacity,
  Image,
  ScrollView,
  ActivityIndicator,
  Alert,
  StyleSheet,
  Platform,
  StatusBar,
} from 'react-native';
import { Feather } from '@expo/vector-icons';
import { fetch } from 'expo/fetch';
import { File } from 'expo-file-system';
import * as ImagePicker from 'expo-image-picker';
import * as Speech from 'expo-speech';
import {
  ActiveProfileBar,
  SafetyProfileModal,
  useSafetyProfile,
} from './components/SafetyProfileModal';
import { FinalWarningCard, SafetyVerdictCard } from './components/SafetyCards';

const API_URL = 'https://mediscanai-403c.onrender.com';

const QUICK_SEARCHES = ['Paracetamol', 'Pan-D', 'Omez'];

export default function App() {
  const [query, setQuery] = useState('');
  const [imageUri, setImageUri] = useState(null);
  const [scanData, setScanData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [darkMode, setDarkMode] = useState(false);

  const {
    mode,
    profile,
    modalVisible,
    setModalVisible,
    switchMode,
    saveProfile,
    clearProfile,
    cancelModal,
  } = useSafetyProfile();

  useEffect(() => {
    return () => {
      Speech.stop();
    };
  }, []);

  const stopVoice = () => {
    Speech.stop();
    setSpeaking(false);
  };

  const playVoice = (text) => {
    if (!text) return;
    Speech.stop();
    setSpeaking(true);

    Speech.speak(text, {
      language: 'hi-IN',
      rate: 0.88,
      onDone: () => setSpeaking(false),
      onStopped: () => setSpeaking(false),
      onError: () => setSpeaking(false),
    });
  };

  const toggleVoice = () => {
    if (speaking) {
      stopVoice();
    } else if (scanData?.voice_script) {
      playVoice(scanData.voice_script);
    }
  };

  const getApiErrorMessage = (data, status) => {
    const detail = data?.detail;

    if (typeof detail === 'string') {
      return detail;
    }

    if (detail && typeof detail === 'object') {
      return (
        detail.message ||
        'Image process nahi ho payi. Please dobara try karein.'
      );
    }

    return data?.message || `Server error: ${status}`;
  };

  const resetScreen = () => {
    stopVoice();
    setScanData(null);
    setImageUri(null);
    setQuery('');
  };

  const handleModeSwitch = (nextMode) => {
    if (nextMode === mode) return;
    stopVoice();
    setScanData(null);
    setImageUri(null);
    switchMode(nextMode);
  };

  const ensureSafetyProfileReady = () => {
    if (mode === 'safety' && !profile?.problem?.trim()) {
      setModalVisible(true);
      return false;
    }
    return true;
  };

  const appendSafetyFields = (formData) => {
    formData.append('mode', mode);
    formData.append('problem', mode === 'safety' ? profile?.problem || '' : '');
    formData.append(
      'conditions',
      JSON.stringify(mode === 'safety' ? profile?.conditions || [] : [])
    );
    formData.append(
      'current_meds_or_allergy',
      mode === 'safety' ? profile?.currentMedsOrAllergy || '' : ''
    );
  };

  // upload camera photo
  const sendImageToServer = async (asset) => {
    if (!ensureSafetyProfileReady()) return;

    const uri = asset.uri;

    stopVoice();
    setImageUri(uri);
    setScanData(null);
    setLoading(true);

    const formData = new FormData();
    formData.append('image', new File(uri));
    appendSafetyFields(formData);

    try {
      const res = await fetch(`${API_URL}/analyze-medicine`, {
        method: 'POST',
        body: formData,
      });

      const data = await res.json();

      if (!res.ok) {
        const errorMessage = getApiErrorMessage(data, res.status);
        throw new Error(errorMessage);
      }

      setScanData(data);
    } catch (err) {
      Alert.alert(
        'Image Quality / Scan Issue',
        err.message || 'Photo scan nahi ho payi. Please dobara try karein.',
        [{ text: 'OK' }]
      );
    } finally {
      setLoading(false);
    }
  };

  const handleCameraScan = async () => {
    if (!ensureSafetyProfileReady()) return;

    const { granted } = await ImagePicker.requestCameraPermissionsAsync();
    if (!granted) {
      Alert.alert('Camera Permission', 'Dawai scan karne ke liye camera access allow kijiye.');
      return;
    }

    const result = await ImagePicker.launchCameraAsync({
      mediaTypes: ['images'],
      quality: 0.8,
    });

    if (result.canceled) return;
    await sendImageToServer(result.assets[0]);
  };

  const handleGalleryPick = async () => {
    if (!ensureSafetyProfileReady()) return;

    const { granted } = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!granted) {
      Alert.alert('Permission Required', 'dawai select karne ke liye gallery access dena hoga.');
      return;
    }

    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ['images'],
      quality: 0.8,
    });

    if (result.canceled) return;
    await sendImageToServer(result.assets[0]);
  };

  const handleTextSearch = async (presetQuery) => {
    const raw = typeof presetQuery === 'string' ? presetQuery : query;
    const trimmed = raw.trim();
    if (!trimmed) return;

    if (!ensureSafetyProfileReady()) return;

    if (typeof presetQuery === 'string') {
      setQuery(presetQuery);
    }

    stopVoice();
    setLoading(true);
    setImageUri(null);
    setScanData(null);

    const formData = new FormData();
    formData.append('medicine_name', trimmed);
    appendSafetyFields(formData);

    try {
      const res = await fetch(`${API_URL}/analyze-medicine`, {
        method: 'POST',
        body: formData,
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(getApiErrorMessage(data, res.status));
      }

      setScanData(data);
    } catch (err) {
      Alert.alert('Search Failed', err.message || 'Backend se connect nahi ho paya.');
    } finally {
      setLoading(false);
    }
  };

  // clean medical theme palette (Deep Teal + Off-White)
  const primary = '#0F766E';
  const primarySoft = darkMode ? '#134E4A' : '#F0FDFA';
  const primaryBorder = darkMode ? '#115E59' : '#99F6E4';
  const bg = darkMode ? '#0F172A' : '#F8FAFC';
  const cardBg = darkMode ? '#1E293B' : '#FFFFFF';
  const textPrimary = darkMode ? '#F8FAFC' : '#0F172A';
  const textSecondary = darkMode ? '#94A3B8' : '#475569';
  const borderCol = darkMode ? '#334155' : '#E2E8F0';

  return (
    <SafeAreaView style={[styles.safeArea, { backgroundColor: bg }]}>
      <StatusBar barStyle={darkMode ? 'light-content' : 'dark-content'} />

      {/* TOP HEADER */}
      <View style={[styles.header, { borderBottomColor: borderCol }]}>
        <View style={styles.headerLeft}>
          {(scanData || imageUri) && (
            <TouchableOpacity onPress={resetScreen} style={styles.backBtn}>
              <Feather name="arrow-left" size={20} color={textPrimary} />
            </TouchableOpacity>
          )}
          <View style={[styles.brandMark, { backgroundColor: primary }]}>
            <Feather name="activity" size={15} color="#FFFFFF" />
          </View>
          <Text style={[styles.brandName, { color: textPrimary }]}>MediScan AI</Text>
        </View>

        <View style={styles.headerRight}>
          <TouchableOpacity
            style={[styles.themeBtn, { backgroundColor: cardBg, borderColor: borderCol }]}
            onPress={() => setDarkMode(!darkMode)}
          >
            <Feather name={darkMode ? 'sun' : 'moon'} size={16} color={textPrimary} />
          </TouchableOpacity>
        </View>
      </View>

      {/* TOP SEARCH BAR (right below header) */}
      <View style={[styles.searchSection, { backgroundColor: bg }]}>
        <View style={[styles.searchBar, { backgroundColor: cardBg, borderColor: borderCol }]}>
          <Feather name="search" size={18} color="#94A3B8" />
          <TextInput
            style={[styles.searchInput, { color: textPrimary }]}
            placeholder="Dawai search karen (e.g. Dolo 650, Pan-D)"
            placeholderTextColor="#94A3B8"
            value={query}
            onChangeText={setQuery}
            onSubmitEditing={() => handleTextSearch()}
            returnKeyType="search"
          />
          {query.length > 0 && (
            <TouchableOpacity onPress={() => setQuery('')} style={styles.clearBtn}>
              <Feather name="x" size={16} color="#94A3B8" />
            </TouchableOpacity>
          )}
          <TouchableOpacity
            style={[
              styles.searchActionBtn,
              { backgroundColor: query.trim() ? primary : '#CBD5E1' },
            ]}
            onPress={() => handleTextSearch()}
            disabled={!query.trim() || loading}
          >
            <Text style={styles.searchActionText}>Search</Text>
          </TouchableOpacity>
        </View>
      </View>

      <ScrollView
        contentContainerStyle={styles.scrollContent}
        keyboardShouldPersistTaps="handled"
      >
        {/* GENERAL / SAFETY MODE TOGGLE */}
        <View
          style={[
            styles.modeToggleWrap,
            { backgroundColor: darkMode ? '#1E293B' : '#E2E8F0', borderColor: borderCol },
          ]}
        >
          <TouchableOpacity
            style={[
              styles.modeToggleBtn,
              mode === 'general' && { backgroundColor: primary },
            ]}
            onPress={() => handleModeSwitch('general')}
          >
            <Text
              style={[
                styles.modeToggleText,
                { color: mode === 'general' ? '#FFFFFF' : textSecondary },
              ]}
            >
              General Mode
            </Text>
          </TouchableOpacity>

          <TouchableOpacity
            style={[
              styles.modeToggleBtn,
              mode === 'safety' && { backgroundColor: primary },
            ]}
            onPress={() => handleModeSwitch('safety')}
          >
            <Text
              style={[
                styles.modeToggleText,
                { color: mode === 'safety' ? '#FFFFFF' : textSecondary },
              ]}
            >
              Safety Mode
            </Text>
          </TouchableOpacity>
        </View>

        {/* ACTIVE SAVED PROFILE BAR (Safety Mode ON hone par) */}
        {mode === 'safety' && (
          <ActiveProfileBar
            profile={profile}
            isDark={darkMode}
            onEdit={() => setModalVisible(true)}
          />
        )}

        {/* HOME UTILITY SCREEN (when no scan result is open) */}
        {!scanData && !loading && (
          <View>
            <View style={[styles.scannerCard, { backgroundColor: cardBg, borderColor: borderCol }]}>
              <View
                style={[
                  styles.scannerIconWrap,
                  { backgroundColor: primarySoft, borderColor: primaryBorder },
                ]}
              >
                <Feather name="camera" size={24} color={primary} />
              </View>

              <Text style={[styles.heroTitle, { color: textPrimary }]}>
                Dawai ki jaankari paayein
              </Text>
              <Text style={[styles.heroSubtitle, { color: textSecondary }]}>
                {mode === 'safety'
                  ? 'Aapki saved problem ke saath safety match check hoga'
                  : 'Check uses, dosage & safety alerts'}
              </Text>

              <TouchableOpacity
                style={[styles.primaryScanBtn, { backgroundColor: primary }]}
                onPress={handleCameraScan}
                activeOpacity={0.85}
              >
                <Feather name="camera" size={18} color="#FFFFFF" />
                <Text style={styles.primaryScanText}> Medicine Scan Karein </Text>
              </TouchableOpacity>

              <TouchableOpacity
                style={[styles.secondaryGalleryBtn, { borderColor: borderCol, backgroundColor: bg }]}
                onPress={handleGalleryPick}
                activeOpacity={0.8}
              >
                <Feather name="image" size={17} color={textPrimary} />
                <Text style={[styles.secondaryGalleryText, { color: textPrimary }]}>
                  Upload from Gallery
                </Text>
              </TouchableOpacity>
            </View>

            {/* QUICK SEARCH CHIPS */}
            <View style={styles.chipsSection}>
              <Text style={[styles.chipsHeading, { color: textSecondary }]}>
                Daily Common use Medicine
              </Text>
              <View style={styles.chipsRow}>
                {QUICK_SEARCHES.map((med) => (
                  <TouchableOpacity
                    key={med}
                    style={[styles.chip, { backgroundColor: cardBg, borderColor: borderCol }]}
                    onPress={() => handleTextSearch(med)}
                  >
                    <Text style={[styles.chipText, { color: textPrimary }]}>{med}</Text>
                  </TouchableOpacity>
                ))}
              </View>
            </View>
          </View>
        )}

        {/* CAPTURED IMAGE PREVIEW */}
        {imageUri && (
          <Image
            source={{ uri: imageUri }}
            style={[styles.previewImg, { borderColor: borderCol }]}
            resizeMode="cover"
          />
        )}

        {/* LOADING INDICATOR */}
        {loading && (
          <View style={[styles.loaderCard, { backgroundColor: cardBg, borderColor: borderCol }]}>
            <ActivityIndicator size="large" color={primary} />
            <Text style={[styles.loaderText, { color: textSecondary }]}>
              {mode === 'safety'
                ? 'Saved problem se safety match ho rha hai...'
                : 'Aapki Dawai analysis ho rhi hai...'}
            </Text>
          </View>
        )}

        {/* RESULT SECTION */}
        {scanData && (
          <View>
            {/* 1. GREEN / YELLOW / RED TOP VERDICT CARD */}
            {scanData.safety_match ? (
              <SafetyVerdictCard safetyMatch={scanData.safety_match} isDark={darkMode} />
            ) : null}

            {/* 2. EXISTING FULL MEDICINE INFO CARD (Red/Yellow me bhi dikhega) */}
            <View style={[styles.resultCard, { backgroundColor: cardBg, borderColor: borderCol }]}>
              <View style={styles.resultTopRow}>
                <TouchableOpacity
                  style={[
                    styles.voiceBtn,
                    { backgroundColor: primarySoft, borderColor: primaryBorder },
                  ]}
                  onPress={toggleVoice}
                >
                  <Feather
                    name={speaking ? 'square' : 'volume-2'}
                    size={16}
                    color={primary}
                  />
                  <Text style={[styles.voiceBtnText, { color: primary }]}>
                    {speaking ? 'Stop/Band karein' : 'Play/sunein'}
                  </Text>
                </TouchableOpacity>

                <TouchableOpacity
                  style={[styles.resetBtn, { borderColor: borderCol, backgroundColor: bg }]}
                  onPress={resetScreen}
                >
                  <Feather name="rotate-ccw" size={15} color={textSecondary} />
                  <Text style={[styles.resetBtnText, { color: textSecondary }]}>Refresh</Text>
                </TouchableOpacity>
              </View>

              {Object.entries(scanData)
                .filter(
                  ([key]) => !['voice_script', 'safety_match', 'final_warning'].includes(key)
                )
                .map(([key, value]) => (
                  <View key={key} style={[styles.fieldBlock, { borderBottomColor: borderCol }]}>
                    <Text style={[styles.fieldLabel, { color: textSecondary }]}>
                      {key.replace(/_/g, ' ').toUpperCase()}
                    </Text>
                    <Text style={[styles.fieldValue, { color: textPrimary }]}>
                      {Array.isArray(value)
                        ? value.join(', ')
                        : typeof value === 'object' && value !== null
                        ? JSON.stringify(value)
                        : String(value)}
                    </Text>
                  </View>
                ))}
            </View>

            {/* 3. BOTTOM FINAL WARNING CARD */}
            {scanData.final_warning ? (
              <FinalWarningCard
                warning={scanData.final_warning}
                color={scanData.safety_match?.color}
                isDark={darkMode}
              />
            ) : null}
          </View>
        )}
      </ScrollView>

      {/* POPUP PROFILE MODAL (Safety Mode) */}
      <SafetyProfileModal
        visible={modalVisible}
        initialProfile={profile}
        isDark={darkMode}
        onSave={(newProfile) => {
          stopVoice();
          setScanData(null);
          saveProfile(newProfile);
        }}
        onCancel={cancelModal}
        onClear={() => {
          stopVoice();
          setScanData(null);
          clearProfile();
        }}
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    paddingTop: Platform.OS === 'android' ? StatusBar.currentHeight : 0,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
    paddingVertical: 12,
    borderBottomWidth: 1,
  },
  headerLeft: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  backBtn: {
    paddingRight: 4,
  },
  brandMark: {
    width: 26,
    height: 26,
    borderRadius: 7,
    alignItems: 'center',
    justifyContent: 'center',
  },
  brandName: {
    fontSize: 17,
    fontWeight: '700',
    letterSpacing: -0.2,
  },
  headerRight: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  themeBtn: {
    padding: 7,
    borderRadius: 6,
    borderWidth: 1,
  },
  searchSection: {
    paddingHorizontal: 16,
    paddingTop: 14,
    paddingBottom: 6,
  },
  searchBar: {
    flexDirection: 'row',
    alignItems: 'center',
    borderWidth: 1,
    borderRadius: 10,
    paddingLeft: 12,
    paddingRight: 6,
    paddingVertical: 6,
    gap: 8,
  },
  searchInput: {
    flex: 1,
    fontSize: 14.5,
    paddingVertical: 6,
  },
  clearBtn: {
    padding: 4,
  },
  searchActionBtn: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 7,
  },
  searchActionText: {
    color: '#FFFFFF',
    fontSize: 13.5,
    fontWeight: '600',
  },
  scrollContent: {
    padding: 16,
    paddingBottom: 36,
  },
  modeToggleWrap: {
    flexDirection: 'row',
    borderRadius: 10,
    padding: 3,
    borderWidth: 1,
    marginBottom: 10,
  },
  modeToggleBtn: {
    flex: 1,
    paddingVertical: 9,
    borderRadius: 8,
    alignItems: 'center',
  },
  modeToggleText: {
    fontSize: 13.5,
    fontWeight: '600',
  },
  scannerCard: {
    borderWidth: 1,
    borderRadius: 14,
    padding: 20,
    alignItems: 'center',
  },
  scannerIconWrap: {
    width: 52,
    height: 52,
    borderRadius: 12,
    borderWidth: 1,
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 14,
  },
  heroTitle: {
    fontSize: 20,
    fontWeight: '700',
    textAlign: 'center',
  },
  heroSubtitle: {
    fontSize: 13.5,
    textAlign: 'center',
    marginTop: 4,
    marginBottom: 20,
  },
  primaryScanBtn: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingVertical: 14,
    borderRadius: 10,
  },
  primaryScanText: {
    color: '#FFFFFF',
    fontSize: 15,
    fontWeight: '600',
  },
  secondaryGalleryBtn: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingVertical: 12,
    borderRadius: 10,
    borderWidth: 1,
    marginTop: 10,
  },
  secondaryGalleryText: {
    fontSize: 14.5,
    fontWeight: '600',
  },
  chipsSection: {
    marginTop: 20,
  },
  chipsHeading: {
    fontSize: 12.5,
    fontWeight: '600',
    marginBottom: 10,
    textTransform: 'uppercase',
    letterSpacing: 0.4,
  },
  chipsRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  chip: {
    paddingVertical: 8,
    paddingHorizontal: 14,
    borderRadius: 8,
    borderWidth: 1,
  },
  chipText: {
    fontSize: 13.5,
    fontWeight: '600',
  },
  previewImg: {
    width: '100%',
    height: 170,
    borderRadius: 12,
    borderWidth: 1,
    marginBottom: 12,
  },
  loaderCard: {
    borderWidth: 1,
    borderRadius: 12,
    padding: 28,
    alignItems: 'center',
    gap: 10,
  },
  loaderText: {
    fontSize: 14,
    fontWeight: '500',
  },
  resultCard: {
    borderWidth: 1,
    borderRadius: 12,
    padding: 16,
    gap: 14,
  },
  resultTopRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  voiceBtn: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
    paddingVertical: 10,
    paddingHorizontal: 12,
    borderRadius: 8,
    borderWidth: 1,
  },
  voiceBtnText: {
    fontSize: 14,
    fontWeight: '600',
  },
  resetBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingVertical: 10,
    paddingHorizontal: 12,
    borderRadius: 8,
    borderWidth: 1,
  },
  resetBtnText: {
    fontSize: 13.5,
    fontWeight: '600',
  },
  fieldBlock: {
    borderBottomWidth: 1,
    paddingBottom: 10,
  },
  fieldLabel: {
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.5,
    marginBottom: 4,
  },
  fieldValue: {
    fontSize: 15,
    lineHeight: 21,
  },
});