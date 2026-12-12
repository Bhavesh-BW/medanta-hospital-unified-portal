import { PpeModule } from './PpeModule';
import { HandwashModule } from './HandwashModule';
import { CounterModule } from './CounterModule';
import { FaceRecognitionModule } from './FaceRecognitionModule';

export const MODULE_REGISTRY = [
  {
    id: 'ppe',
    title: 'ICU PPE Compliance',
    subtitle: 'Mask & Cap Protocol · 3 Feeds',
    icon: '🛡️',
    badge: 'LIVE',
    badgeType: 'live',
    component: PpeModule,
    defaultPort: {
      local: 8186,
      server: 31018,
    },
  },
  {
    id: 'handwash',
    title: 'Hand Hygiene & Scrub',
    subtitle: 'OT Basin · WHO 20s Target',
    icon: '🧼',
    badge: 'LIVE',
    badgeType: 'live',
    component: HandwashModule,
    defaultPort: {
      local: 8196,
      server: 31020,
    },
  },
  {
    id: 'counter',
    title: 'Cash & Service Counter',
    subtitle: 'Queue & Rush · Shift Stats',
    icon: '💳',
    badge: 'LIVE',
    badgeType: 'live',
    component: CounterModule,
    defaultPort: {
      local: 8195,
      server: 31019,
    },
  },
  {
    id: 'vehicle',
    title: 'Vehicle & Gate Journey',
    subtitle: 'ANPR & Parking · Multi-Gate',
    icon: '🚗',
    badge: 'LIVE',
    badgeType: 'live',
    component: null,
    defaultPort: {
      local: 8190,
      server: 31016,
    },
  },
  {
    id: 'face',
    title: 'Biometric Face & Threat Hub',
    subtitle: 'Demographics & Blacklist Alert',
    icon: '👤',
    badge: 'LIVE',
    badgeType: 'live',
    component: FaceRecognitionModule,
    defaultPort: {
      local: 8198,
      server: 31017,
    },
  },
  {
    id: 'attendance',
    title: 'Employee Attendance & Movement',
    subtitle: 'Biometric In/Out · Department Ops',
    icon: '👥',
    badge: 'LIVE',
    badgeType: 'live',
    component: null,
    defaultPort: {
      local: 8199,
      server: 31022,
    },
    path: '/?org=medanta',
  },
];
