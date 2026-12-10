use super::*;

impl SummationOrderBackend for ReferenceDeviceMemory {
    fn set_summation(&mut self, summation: Summation) {
        self.summation = summation;
    }

    fn summation(&self) -> Summation {
        self.summation
    }
}
