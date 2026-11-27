const APK_RELEASE_URL =
  'https://github.com/rttss-sahil/courtpulse/releases/download/v1.0.0/courtpulse-v1.0.0-android-release.apk';

export function onRequest() {
  return new Response(null, {
    status: 302,
    headers: {
      Location: APK_RELEASE_URL,
      'Cache-Control': 'public, max-age=120',
      'Access-Control-Allow-Origin': '*',
    },
  });
}
