import { PpeModule } from './PpeModule';
import { CounterModule } from './CounterModule';
import { FaceRecognitionModule } from './FaceRecognitionModule';

export const MODULE_REGISTRY = [
  {
    id: 'ppe',
    title: 'Kitchen Hygiene',
    subtitle: 'Live kitchen camera · gloves, mask, hair cover',
    icon: '🥐',
    badge: 'LIVE',
    badgeType: 'live',
    component: PpeModule,
    defaultPort: {
      local: 8192,
      server: 31018,
    },
  },
  {
    id: 'counter',
    title: 'Cash Counter',
    subtitle: 'Harley’s Counter Branch 1 · queue and staff',
    icon: '🧾',
    badge: 'LIVE',
    badgeType: 'live',
    component: CounterModule,
    defaultPort: {
      local: 8195,
      server: 31019,
    },
  },
  {
    id: 'attendance',
    title: 'Staff Attendance',
    subtitle: 'Packaging check-in · face enrollment',
    icon: '👤',
    badge: 'LIVE',
    badgeType: 'live',
    component: FaceRecognitionModule,
    defaultPort: {
      local: 8191,
      server: 31017,
    },
  },
  {
    id: 'seating',
    title: 'Customer Seating',
    subtitle: 'Table wait time · close and wide cameras',
    icon: '🪑',
    badge: 'LIVE',
    badgeType: 'live',
    defaultPort: {
      local: 8193,
      server: 31020,
    },
  },
  {
    id: 'orders',
    title: 'Cake Orders',
    subtitle: 'Table 1 · mock till order · wrong cake alert',
    icon: '🎂',
    badge: 'LIVE',
    badgeType: 'live',
    path: '/orders',
    defaultPort: {
      local: 8193,
      server: 31020,
    },
  },
  {
    id: 'customers',
    title: 'Customers',
    subtitle: 'Same guest on every camera · time in the shop',
    icon: '🧁',
    badge: 'LIVE',
    badgeType: 'live',
    path: '/customers',
    defaultPort: {
      local: 8193,
      server: 31020,
    },
  },
];
